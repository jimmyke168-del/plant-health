/*
 * 番茄葉片辨識（手機版）：在瀏覽器裡用 onnxruntime-web 執行跟電腦版同一個 ONNX 模型。
 *
 * 前處理要跟 ultralytics／電腦版完全一樣，結果才會一致：
 *   短邊縮放到 224（PIL 的 BILINEAR，縮小時會先做平均，不是單純取點）→ 中央裁切 224x224 → RGB → 除以 255
 * 這裡自己實作 PIL 的縮放演算法，而不是用 canvas 縮圖，因為瀏覽器的縮圖方式各家不同，會讓結果有落差。
 */
(function () {
  const DISEASE_INFO = [
    ["healthy", { name: "健康", problem: "葉片外觀正常，沒有發現明顯病徵。", advice: "維持目前的澆水與通風習慣，並定期檢查葉片的正面與背面。" }],
    ["Bacterial_spot", { name: "細菌性斑點病", problem: "葉片出現小而暗褐、邊緣呈水浸狀的斑點，嚴重時葉片發黃落葉，果實表面也會長出粗糙斑點。", advice: "摘除並清理病葉；澆水時避免淋濕葉面、保持通風；工具使用前後消毒，避免在葉片潮濕時進行修剪。" }],
    ["Early_blight", { name: "早疫病", problem: "多從下層老葉開始，出現帶同心輪紋的褐色斑點（像靶心），病斑周圍的葉片常會變黃。", advice: "摘除病葉並帶離栽培區；改用貼近根部的澆水方式、避免葉面潮濕；植株間保持通風並做好輪作。" }],
    ["Late_blight", { name: "晚疫病", problem: "葉片出現灰綠到暗褐色的水浸狀大斑，潮濕時葉背會長出白色黴層；低溫高濕時擴散速度很快。", advice: "發現後儘快移除並銷毀病株，避免擴散；降低濕度、加強通風；情況嚴重請儘速洽詢植物醫師或農業單位。" }],
    ["Leaf_Mold", { name: "葉黴病", problem: "葉片正面出現淡黃色斑塊，對應的葉背長出橄欖綠到灰褐色的黴層，多發生在高濕悶熱的環境。", advice: "降低濕度並加強通風；避免葉面積水；摘除病葉，並讓植株之間保持適當間距。" }],
    ["Septoria", { name: "斑枯病（Septoria 葉斑病）", problem: "葉片出現許多小型圓斑，中央灰白、邊緣深褐，常由下層葉片往上蔓延，嚴重時葉片枯黃脫落。", advice: "摘除下層病葉；澆水避免濺到葉片，可鋪覆蓋物減少泥水噴濺；植株間保持通風並輪作。" }],
    ["Spider_mites", { name: "二點葉蟎（紅蜘蛛）", problem: "葉片出現細小的黃白色斑點，葉背可能有細絲網與微小蟎蟲，嚴重時葉片乾枯；乾燥炎熱的環境容易發生。", advice: "用清水沖洗葉背並提高周圍濕度；摘除受害嚴重的葉片；必要時使用合法登記的防治資材，並依標示使用。" }],
    ["Target_Spot", { name: "靶斑病", problem: "葉片出現褐色、帶同心輪紋的圓形斑點，外觀和早疫病很相似，嚴重時葉片枯黃落葉。", advice: "摘除病葉並清理落葉；加強通風、避免葉面潮濕；因為和早疫病相似，不確定時建議請專業人員確認。" }],
    ["Yellow_Leaf_Curl", { name: "黃化捲葉病毒", problem: "新葉變小、向上捲曲且葉片黃化，植株生長遲緩；主要由粉蝨傳播，染病後無法治癒。", advice: "立即移除並銷毀病株；以黃色黏板、防蟲網防治粉蝨；日後改用抗病品種。" }],
    ["mosaic_virus", { name: "嵌紋病毒", problem: "葉片出現深淺綠色相間的嵌紋、葉面皺縮或變形；可透過接觸、工具與種子傳播，染病後無法治癒。", advice: "移除病株；操作前後洗手並消毒工具，先處理健康植株、最後才處理疑似病株；選用抗病品種與健康種子。" }],
  ];
  const UNCERTAIN_INFO = { name: "無法確定", problem: "AI的信心不足，可能是照片模糊、背景雜亂、光線不佳，或病徵還不明顯。", advice: "請把葉片放在畫面中央、讓光線均勻、背景盡量單純後重新拍攝；仍然不確定時請人工檢查。" };
  const DISCLAIMER = "※ 以上為一般性參考資訊，AI判斷可能有誤，不能取代專業診斷；用藥請依法規並諮詢農業專業人員。";

  function diseaseInfo(className) {
    const lower = className.toLowerCase();
    for (const [key, info] of DISEASE_INFO) if (lower.includes(key.toLowerCase())) return info;
    return { name: className.replace("Tomato___", "").replaceAll("_", " "), problem: "目前沒有這個類別的中文說明。", advice: "建議請專業人員協助確認。" };
  }

  // ---------- PIL 的 BILINEAR 縮放（含縮小時的抗鋸齒），逐列、逐行兩次 ----------
  function coeffs(inSize, outSize) {
    const scale = inSize / outSize, filterscale = Math.max(scale, 1), support = filterscale;
    const out = [];
    for (let xx = 0; xx < outSize; xx++) {
      const center = (xx + 0.5) * scale, ss = 1 / filterscale;
      const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
      const xmax = Math.min(Math.trunc(center + support + 0.5), inSize);
      const w = [];
      let sum = 0;
      for (let x = xmin; x < xmax; x++) {
        const t = Math.abs((x - center + 0.5) * ss);
        const v = t < 1 ? 1 - t : 0;
        w.push(v); sum += v;
      }
      for (let i = 0; i < w.length; i++) w[i] = sum ? w[i] / sum : 0;
      out.push([xmin, w]);
    }
    return out;
  }

  function resizePIL(src, sw, sh, dw, dh) {          // src: RGBA Uint8ClampedArray
    const tmp = new Uint8ClampedArray(dw * sh * 3);  // 先水平
    const cx = coeffs(sw, dw);
    for (let y = 0; y < sh; y++) {
      const row = y * sw * 4;
      for (let x = 0; x < dw; x++) {
        const [x0, w] = cx[x];
        let r = 0, g = 0, b = 0;
        for (let i = 0; i < w.length; i++) {
          const p = row + (x0 + i) * 4;
          r += src[p] * w[i]; g += src[p + 1] * w[i]; b += src[p + 2] * w[i];
        }
        const o = (y * dw + x) * 3;
        tmp[o] = Math.round(r); tmp[o + 1] = Math.round(g); tmp[o + 2] = Math.round(b);
      }
    }
    const out = new Uint8ClampedArray(dw * dh * 3);  // 再垂直
    const cy = coeffs(sh, dh);
    for (let y = 0; y < dh; y++) {
      const [y0, w] = cy[y];
      for (let x = 0; x < dw; x++) {
        let r = 0, g = 0, b = 0;
        for (let i = 0; i < w.length; i++) {
          const p = ((y0 + i) * dw + x) * 3;
          r += tmp[p] * w[i]; g += tmp[p + 1] * w[i]; b += tmp[p + 2] * w[i];
        }
        const o = (y * dw + x) * 3;
        out[o] = Math.round(r); out[o + 1] = Math.round(g); out[o + 2] = Math.round(b);
      }
    }
    return out;
  }

  function preprocess(source, size) {
    // source：<img>、<video> 截下的 canvas、或 ImageBitmap（瀏覽器會自動處理照片的 EXIF 方向）
    let sw = source.naturalWidth || source.videoWidth || source.width;
    let sh = source.naturalHeight || source.videoHeight || source.height;
    // 手機照片動輒 1200 萬畫素，先用 canvas 縮到短邊 6 倍目標大小，再用 PIL 演算法縮到 224（對結果幾乎沒影響）
    const pre = Math.min(1, (size * 6) / Math.min(sw, sh));
    const cw = Math.round(sw * pre), ch = Math.round(sh * pre);
    const canvas = document.createElement("canvas");
    canvas.width = cw; canvas.height = ch;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(source, 0, 0, cw, ch);
    const rgba = ctx.getImageData(0, 0, cw, ch).data;

    const [nw, nh] = cw <= ch ? [size, Math.trunc((size * ch) / cw)] : [Math.trunc((size * cw) / ch), size];
    const small = resizePIL(rgba, cw, ch, nw, nh);
    const left = Math.round((nw - size) / 2), top = Math.round((nh - size) / 2);
    const plane = size * size, data = new Float32Array(3 * plane);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const p = ((y + top) * nw + (x + left)) * 3, o = y * size + x;
        data[o] = small[p] / 255; data[plane + o] = small[p + 1] / 255; data[2 * plane + o] = small[p + 2] / 255;
      }
    }
    return data;
  }

  class TomatoClassifier {
    async load(base, onProgress) {
      ort.env.wasm.numThreads = 1;                 // GitHub Pages 不支援多執行緒需要的標頭，用單執行緒
      ort.env.wasm.wasmPaths = new URL(base + "ort/", location.href).href;  // 要用完整網址，相對路徑會載入失敗
      const labels = await (await fetch(base + "model/labels.json")).json();
      this.names = labels.names; this.size = labels.imgsz;
      const res = await fetch(base + "model/tomato.onnx");
      const total = +res.headers.get("content-length") || 0;
      const reader = res.body.getReader(); const chunks = []; let got = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value); got += value.length;
        if (onProgress && total) onProgress(got / total);
      }
      const buf = new Uint8Array(got); let off = 0;
      for (const c of chunks) { buf.set(c, off); off += c.length; }
      this.session = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
      this.input = this.session.inputNames[0];
    }

    async probs(source) {
      const tensor = new ort.Tensor("float32", preprocess(source, this.size), [1, 3, this.size, this.size]);
      const out = await this.session.run({ [this.input]: tensor });
      return Array.from(out[this.session.outputNames[0]].data);
    }

    async classify(source, threshold) {
      const p = await this.probs(source);
      const order = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
      const [conf, idx] = order[0];
      const className = this.names[idx];
      const healthy = className.toLowerCase().includes("healthy");
      const status = conf < threshold ? "無法確定" : healthy ? "健康" : "不健康";
      const info = status === "無法確定" ? UNCERTAIN_INFO : diseaseInfo(className);
      return {
        status, className, confidence: conf, name: info.name, problem: info.problem, advice: info.advice,
        guess: diseaseInfo(className).name,
        top3: order.slice(0, 3).map(([v, i]) => ({ name: diseaseInfo(this.names[i]).name, prob: v })),
      };
    }
  }

  window.TomatoClassifier = TomatoClassifier;
  window.TOMATO_DISCLAIMER = DISCLAIMER;
})();
