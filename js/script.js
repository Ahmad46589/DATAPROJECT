/*
 * منطق واجهة التوقّع.
 * يستخدم نموذجًا محليًا يُدرَّب داخل المتصفح من HEART_DATASET
 * (المُضمَّن حرفيًا من ملف heart_disease_dataset.csv)، دون أي خدمة خارجية.
 */
(function () {
  "use strict";

  /* ربط حقول النموذج بأسماء أعمدة ملف البيانات (كما هي في الملف). */
  var FIELD_COLUMNS = [
    { id: "age", column: "Age", numeric: true, label: "العمر" },
    { id: "gender", column: "Gender", numeric: false, label: "الجنس" },
    { id: "cholesterol", column: "Cholesterol", numeric: true, label: "الكوليسترول" },
    { id: "bloodpressure", column: "Blood Pressure", numeric: true, label: "ضغط الدم" },
    { id: "heartrate", column: "Heart Rate", numeric: true, label: "معدل ضربات القلب" },
    { id: "smoking", column: "Smoking", numeric: false, label: "التدخين" },
    { id: "alcohol", column: "Alcohol Intake", numeric: false, label: "تعاطي الكحول" },
    { id: "exercisehours", column: "Exercise Hours", numeric: true, label: "ساعات التمرين" },
    { id: "familyhistory", column: "Family History", numeric: false, label: "تاريخ عائلي للإصابة" },
    { id: "diabetes", column: "Diabetes", numeric: false, label: "داء السكري" },
    { id: "obesity", column: "Obesity", numeric: false, label: "السمنة" },
    { id: "stresslevel", column: "Stress Level", numeric: true, label: "مستوى التوتر" },
    { id: "bloodsugar", column: "Blood Sugar", numeric: true, label: "سكر الدم" },
    { id: "angina", column: "Exercise Induced Angina", numeric: false, label: "ذبحة صدرية عند الجهد" },
    { id: "chestpain", column: "Chest Pain Type", numeric: false, label: "نوع ألم الصدر" }
  ];

  /* عناصر الواجهة. */
  var form = document.getElementById("predict-form");
  var sampleBtn = document.getElementById("sample-btn");
  var predictBtn = document.getElementById("predict-btn");
  var formError = document.getElementById("form-error");
  var modelNote = document.getElementById("model-note");

  var stateIdle = document.getElementById("state-idle");
  var stateLoading = document.getElementById("state-loading");
  var stateResult = document.getElementById("state-result");

  var verdictBadge = document.getElementById("verdict-badge");
  var verdictText = document.getElementById("verdict-text");
  var probabilityBlock = document.getElementById("probability-block");
  var probabilityValue = document.getElementById("probability-value");
  var probabilityBar = document.getElementById("probability-bar");

  var model = null;

  function el(id) { return document.getElementById(id); }

  function updateModelNote(m) {
    modelNote.innerHTML =
      "النموذج: انحدار لوجستي دُرِّب داخل المتصفح على <b>" + m.trainingRows +
      "</b> سجل من ملف البيانات &mdash; الدقّة على نفس بيانات الملف: <b>" +
      (m.accuracy * 100).toFixed(2) + "%</b>.";
  }

  /* تدريب النموذج مرة واحدة ثم إعادة استخدامه. */
  function ensureModel() {
    if (model) return model;
    if (typeof HEART_DATASET === "undefined" || typeof buildHeartModel !== "function") {
      throw new Error("تعذّر تحميل بيانات الملف أو النموذج.");
    }
    model = buildHeartModel(HEART_DATASET);
    updateModelNote(model);
    return model;
  }

  function showState(name) {
    stateIdle.hidden = name !== "idle";
    stateLoading.hidden = name !== "loading";
    stateResult.hidden = name !== "result";
  }

  function setLoading(isLoading) {
    predictBtn.disabled = isLoading;
    sampleBtn.disabled = isLoading;
    predictBtn.classList.toggle("is-loading", isLoading);
  }

  function setFormError(message) {
    if (message) {
      formError.textContent = message;
      formError.hidden = false;
    } else {
      formError.textContent = "";
      formError.hidden = true;
    }
  }

  /* جمع قيم النموذج والتحقق منها، وإرجاع كائن مرتبط بأعمدة الملف. */
  function collectValues() {
    var values = {};
    var missing = [];

    for (var i = 0; i < FIELD_COLUMNS.length; i++) {
      var f = FIELD_COLUMNS[i];
      var node = el(f.id);
      var raw = node.value.trim();

      if (raw === "") { missing.push(f.label); continue; }

      if (f.numeric) {
        var num = parseFloat(raw);
        if (isNaN(num)) { missing.push(f.label); continue; }
        values[f.column] = num;
      } else {
        values[f.column] = raw;
      }
    }

    return { values: values, missing: missing };
  }

  function renderResult(outcome) {
    var isHigh = outcome.prediction === 1;

    verdictText.textContent = isHigh
      ? "خطر مرتفع للإصابة بأمراض القلب"
      : "خطر منخفض للإصابة بأمراض القلب";
    verdictBadge.classList.toggle("is-high", isHigh);
    verdictBadge.classList.toggle("is-low", !isHigh);

    var percent = outcome.probability * 100;
    probabilityBlock.hidden = false;
    probabilityValue.textContent = percent.toFixed(1) + "%";
    probabilityBar.classList.toggle("is-high", isHigh);
    probabilityBar.classList.toggle("is-low", !isHigh);
    probabilityBar.style.width = "0%";
    requestAnimationFrame(function () {
      probabilityBar.style.width = Math.max(2, Math.min(100, percent)) + "%";
    });

    showState("result");
  }

  /* تعبئة النموذج بسجل عشوائي من ملف البيانات. */
  sampleBtn.addEventListener("click", function () {
    if (typeof HEART_DATASET === "undefined") return;

    var cols = HEART_DATASET.columns;
    var rows = HEART_DATASET.rows;
    var row = rows[Math.floor(Math.random() * rows.length)];

    for (var i = 0; i < FIELD_COLUMNS.length; i++) {
      var f = FIELD_COLUMNS[i];
      var idx = cols.indexOf(f.column);
      if (idx !== -1) el(f.id).value = row[idx];
    }
    setFormError("");
  });

  form.addEventListener("submit", function (event) {
    event.preventDefault();

    var collected = collectValues();
    if (collected.missing.length > 0) {
      setFormError("يرجى إدخال قيم صحيحة للحقول التالية: " + collected.missing.join("، ") + ".");
      return;
    }

    setFormError("");
    setLoading(true);
    showState("loading");

    /* تأجيل الحساب لحظةً حتى يُعرض مؤشر التحميل. */
    setTimeout(function () {
      try {
        var m = ensureModel();
        var outcome = m.predict(collected.values);
        renderResult(outcome);
      } catch (err) {
        setFormError("تعذّر إجراء التوقّع: " + (err && err.message ? err.message : "خطأ غير متوقع."));
      } finally {
        setLoading(false);
      }
    }, 40);
  });

  /* تدريب النموذج في الخلفية بعد اكتمال تحميل الصفحة. */
  window.addEventListener("load", function () {
    setTimeout(function () {
      try {
        ensureModel();
      } catch (err) {
        modelNote.textContent = "تعذّر تدريب النموذج من ملف البيانات.";
      }
    }, 60);
  });

  showState("idle");
})();
