/*
 * نموذج خطر أمراض القلب.
 * كل الإحصاءات المستخدمة هنا (النطاقات الرقمية، قوائم الفئات، معاملات النموذج)
 * تُشتقّ أثناء التشغيل حصريًا من HEART_DATASET المُضمَّن حرفيًا من
 * ملف heart_disease_dataset.csv، دون أي بيانات خارجية.
 */
(function (root) {
  "use strict";

  var TARGET = "Heart Disease";

  function sigmoid(z) {
    if (z >= 0) return 1 / (1 + Math.exp(-z));
    var e = Math.exp(z);
    return e / (1 + e);
  }

  function uniqueSorted(values) {
    var seen = Object.create(null);
    var out = [];
    for (var i = 0; i < values.length; i++) {
      var v = values[i];
      if (!seen[v]) { seen[v] = true; out.push(v); }
    }
    out.sort();
    return out;
  }

  /*
   * يدرّب مصنّف انحدار لوجستي على البيانات المُضمَّنة.
   * الأعمدة الفئوية تُرمَّز One-Hot (مع إسقاط أول فئة)،
   * والأعمدة الرقمية تُوحَّد باستخدام متوسطها وانحرافها المعياري من البيانات نفسها.
   */
  function buildHeartModel(dataset) {
    var cols = dataset.columns;
    var rows = dataset.rows;
    var targetIdx = cols.indexOf(TARGET);

    var featureIdx = [];
    for (var c = 0; c < cols.length; c++) {
      if (c !== targetIdx) featureIdx.push(c);
    }

    // تقسيم الأعمدة إلى رقمية وفئوية بالاعتماد على البيانات نفسها.
    var numeric = [];
    var categorical = [];
    for (var k = 0; k < featureIdx.length; k++) {
      var ci = featureIdx[k];
      var isText = false;
      for (var r = 0; r < rows.length; r++) {
        if (typeof rows[r][ci] === "string") { isText = true; break; }
      }
      if (isText) categorical.push(ci); else numeric.push(ci);
    }

    // إحصاءات توحيد الأعمدة الرقمية.
    var stats = {};
    for (var n = 0; n < numeric.length; n++) {
      var ni = numeric[n];
      var sum = 0, sumSq = 0;
      for (var r1 = 0; r1 < rows.length; r1++) {
        var x = Number(rows[r1][ni]);
        sum += x;
        sumSq += x * x;
      }
      var mean = sum / rows.length;
      var variance = sumSq / rows.length - mean * mean;
      stats[ni] = { mean: mean, std: Math.sqrt(variance) || 1 };
    }

    // قوائم فئات الأعمدة الفئوية.
    var levels = {};
    for (var m = 0; m < categorical.length; m++) {
      var mi = categorical[m];
      var vals = [];
      for (var r2 = 0; r2 < rows.length; r2++) vals.push(String(rows[r2][mi]));
      levels[mi] = uniqueSorted(vals);
    }

    var dim = numeric.length;
    for (var p = 0; p < categorical.length; p++) dim += levels[categorical[p]].length - 1;

    function encode(row) {
      var x = new Array(dim);
      var pos = 0;
      for (var a = 0; a < numeric.length; a++) {
        var s = stats[numeric[a]];
        x[pos++] = (Number(row[numeric[a]]) - s.mean) / s.std;
      }
      for (var b = 0; b < categorical.length; b++) {
        var ci2 = categorical[b];
        var list = levels[ci2];
        var v = String(row[ci2]);
        for (var d = 1; d < list.length; d++) x[pos++] = (v === list[d]) ? 1 : 0;
      }
      return x;
    }

    // تهيئة مصفوفات التدريب.
    var X = [], Y = [];
    for (var t = 0; t < rows.length; t++) {
      X.push(encode(rows[t]));
      Y.push(Number(rows[t][targetIdx]));
    }

    // نزول التدرج بالدفعة الكاملة مع تنظيم L2.
    var weights = new Array(dim + 1);
    for (var i = 0; i < weights.length; i++) weights[i] = 0;

    var lr = 0.3;
    var iters = 3000;
    var lambda = 0.001;
    var N = X.length;

    for (var it = 0; it < iters; it++) {
      var grad = new Array(dim + 1);
      for (var g = 0; g < grad.length; g++) grad[g] = 0;

      for (var s1 = 0; s1 < N; s1++) {
        var xi = X[s1];
        var z = weights[0];
        for (var f = 0; f < dim; f++) z += weights[f + 1] * xi[f];
        var err = sigmoid(z) - Y[s1];
        grad[0] += err;
        for (var f1 = 0; f1 < dim; f1++) grad[f1 + 1] += err * xi[f1];
      }

      weights[0] -= lr * grad[0] / N;
      for (var f2 = 0; f2 < dim; f2++) {
        weights[f2 + 1] -= lr * (grad[f2 + 1] / N + lambda * weights[f2 + 1]);
      }
    }

    // قياس الدقّة على بيانات الملف نفسها.
    var correct = 0;
    for (var v = 0; v < N; v++) {
      var xv = X[v];
      var zz = weights[0];
      for (var f3 = 0; f3 < dim; f3++) zz += weights[f3 + 1] * xv[f3];
      if ((sigmoid(zz) >= 0.5 ? 1 : 0) === Y[v]) correct++;
    }

    function rowFromValues(values) {
      var row = new Array(cols.length);
      for (var c2 = 0; c2 < cols.length; c2++) row[c2] = values[cols[c2]];
      return row;
    }

    return {
      dimension: dim,
      trainingRows: N,
      accuracy: correct / N,
      predict: function (values) {
        var x = encode(rowFromValues(values));
        var z = weights[0];
        for (var f4 = 0; f4 < dim; f4++) z += weights[f4 + 1] * x[f4];
        var probability = sigmoid(z);
        return {
          probability: probability,
          prediction: probability >= 0.5 ? 1 : 0
        };
      }
    };
  }

  root.buildHeartModel = buildHeartModel;
})(typeof globalThis !== "undefined" ? globalThis : this);
