import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "knn.pkl"), "rb") as f:
    model = pickle.load(f)

# Assumed label encoding (alphabetical). Check it against your training notebook.
FIELDS = {
    "Education": {"Bachelors": 0, "Masters": 1, "PHD": 2},
    "JoiningYear": {str(y): y for y in range(2012, 2019)},
    "City": {"Bangalore": 0, "New Delhi": 1, "Pune": 2},
    "PaymentTier": {"1": 1, "2": 2, "3": 3},
    "Age": {str(a): a for a in range(22, 42)},
    "Gender": {"Female": 0, "Male": 1},
}
LABELS = {"JoiningYear": "Joining year", "PaymentTier": "Payment tier",
          "EverBenched": "Ever benched", "ExperienceInCurrentDomain": "Experience in domain (years)"}
SLIDERS = ("JoiningYear", "Age", "ExperienceInCurrentDomain")
DEFAULTS = {"Education": "Bachelors", "JoiningYear": "2015", "City": "Bangalore",
            "PaymentTier": "3", "Age": "28", "Gender": "Female",
            "EverBenched": "No", "ExperienceInCurrentDomain": "2"}

# Extra columns of the employee dataset, added only if the model was trained with them.
EXTRA = {
    "EverBenched": {"No": 0, "Yes": 1},
    "ExperienceInCurrentDomain": {str(n): n for n in range(0, 8)},
}
trained_names = list(getattr(model, "feature_names_in_", []))
for name, options in EXTRA.items():
    if name in trained_names or (not trained_names and getattr(model, "n_features_in_", 6) == 8):
        FIELDS[name] = options
print("Model expects:", trained_names or f"{getattr(model, 'n_features_in_', '?')} unnamed columns")

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Will they stay?</title>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=Space+Mono:wght@400;700&display=swap" rel="stylesheet">
<style>
:root{--bg:#0d0f1a;--panel:#171a2b;--line:#2c3150;--text:#eef0ff;--dim:#9aa0c3;--accent:#c6ff3d;--stay:#3ee6a8;--leave:#ff5c6c;--mood:var(--accent)}
*{box-sizing:border-box}
body{margin:0;min-height:100vh;background:var(--bg);color:var(--text);font-family:'Space Grotesk',system-ui,sans-serif;overflow-x:hidden}
body[data-kind=stay]{--mood:var(--stay)}
body[data-kind=leave]{--mood:var(--leave)}
.glow{position:fixed;width:60vmax;height:60vmax;border-radius:50%;background:radial-gradient(circle,var(--mood),transparent 65%);opacity:.14;pointer-events:none;left:0;top:0;transform:translate(-50%,-50%);transition:background .6s}
.ticker{overflow:hidden;white-space:nowrap;border-bottom:1px solid var(--line);font:12px 'Space Mono',monospace;color:var(--dim);padding:8px 0}
.ticker span{display:inline-block;animation:ticker 25s linear infinite}
header{text-align:center;padding:36px 16px 0}
h1{font-size:clamp(2.6rem,8vw,5.5rem);margin:0;line-height:1;letter-spacing:-.04em}
h1 i{display:inline-block;font-style:normal;animation:drop .7s cubic-bezier(.2,1.7,.4,1) both}
h1 i.hi{color:var(--mood);transition:color .5s}
header p{color:var(--dim)}
main{position:relative;display:grid;grid-template-columns:minmax(280px,360px) minmax(0,560px);gap:48px;justify-content:center;padding:0 16px 56px;align-items:start}

/* badge */
.stage{perspective:900px;display:flex;flex-direction:column;align-items:center}
.swing{transform-origin:50% 0;display:flex;flex-direction:column;align-items:center}
.strap{width:26px;height:90px;background:repeating-linear-gradient(45deg,var(--mood) 0 8px,#0d0f1a 8px 14px);transition:background .5s}
.clip{width:52px;height:20px;border-radius:6px;background:linear-gradient(#e6e8f5,#777d9e);margin-bottom:-6px;z-index:2}
.badge{width:290px;background:#f4f5fb;color:#14162a;border-radius:22px;padding:22px;position:relative;overflow:hidden;box-shadow:0 30px 60px #0009,0 0 0 3px var(--mood);transform-style:preserve-3d;transition:transform .15s,box-shadow .5s}
.badge::after{content:"";position:absolute;inset:0;background:linear-gradient(115deg,transparent 35%,#7df9ff55 45%,#ff8ae255 55%,transparent 65%);background-size:250% 100%;animation:foil 5s linear infinite;pointer-events:none}
.badge small{font:700 11px 'Space Mono',monospace;color:#666b8c}
.face{width:92px;height:92px;border-radius:50%;margin:14px auto;background:#14162a;display:grid;place-items:center}
.face svg{width:64px;height:64px;fill:none;stroke:#c6ff3d;stroke-width:3;stroke-linecap:round}
.face path{transition:d .5s}
.badge dl{display:grid;grid-template-columns:auto 1fr;gap:6px 12px;margin:0;font-size:14px}
.badge dt{color:#666b8c}
.badge dd{margin:0;text-align:right;font-weight:700}
.bars{height:34px;margin-top:18px;background:repeating-linear-gradient(90deg,#14162a 0 2px,transparent 2px 5px,#14162a 5px 9px,transparent 9px 11px)}
.laser{position:absolute;left:0;right:0;height:4px;top:-10px;background:#ff2d55;box-shadow:0 0 20px 6px #ff2d55;opacity:0}
.busy .laser{opacity:1;animation:scan .7s ease-in-out infinite alternate}
.stamp{position:absolute;bottom:14px;left:50%;transform:translate(-50%,0) rotate(-14deg);border:5px solid;border-radius:12px;padding:4px 14px;font:700 30px 'Space Mono',monospace;background:#f4f5fbd9;display:none}
.stamp.show{display:block;animation:slam .5s cubic-bezier(.3,1.5,.5,1) both}
[data-kind=stay] .stamp{color:#0a8f62}
[data-kind=leave] .stamp{color:#d6213a}

/* panel */
.panel{background:var(--panel);border:1px solid var(--line);border-radius:28px;padding:28px;margin-top:40px;animation:rise .8s ease both}
fieldset{border:0;padding:0;margin:0 0 22px;min-width:0}
legend,.row{font-weight:700;margin-bottom:10px}
.row{display:flex;justify-content:space-between}
output{font-family:'Space Mono',monospace;color:var(--accent)}
.chips{display:flex;gap:8px;flex-wrap:wrap}
.chips label{flex:1;min-width:80px}
.chips input{position:absolute;opacity:0;pointer-events:none}
.chips span{display:block;text-align:center;padding:12px 8px;border:1px solid var(--line);border-radius:12px;cursor:pointer;transition:.2s}
.chips span:hover{transform:translateY(-3px);border-color:var(--accent)}
.chips input:checked+span{background:var(--accent);border-color:var(--accent);color:#0d0f1a;font-weight:700}
.chips input:focus-visible+span{outline:3px solid #fff}
input[type=range]{width:100%;accent-color:var(--accent);cursor:pointer}
button{width:100%;padding:18px;border:0;border-radius:16px;font:700 1.15rem 'Space Grotesk',system-ui,sans-serif;background:var(--accent);color:#0d0f1a;cursor:pointer;box-shadow:0 6px 0 #6f9418;transition:transform .1s,box-shadow .1s}
button:active{transform:translateY(5px);box-shadow:0 1px 0 #6f9418}
button:disabled{opacity:.6;cursor:wait}
.result{margin-top:26px;border-top:1px dashed var(--line);padding-top:22px}
.result h2{margin:0;color:var(--mood);font-size:1.8rem}
.result p{color:var(--dim);margin:6px 0 16px}
.meter{height:14px;border-radius:20px;background:#0d0f1a;overflow:hidden}
.meter div{height:100%;width:0;background:var(--mood);transition:width 1.2s cubic-bezier(.2,.8,.2,1)}
.score{font:700 3rem 'Space Mono',monospace}
.votes{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
.votes i{width:22px;height:22px;border-radius:50%;background:var(--stay);animation:pop .5s cubic-bezier(.2,1.8,.4,1) both}
.votes i.left{background:var(--leave)}
.history{list-style:none;padding:0;margin:18px 0 0;font:12px 'Space Mono',monospace;color:var(--dim)}
.history li{padding:6px 0;border-top:1px solid var(--line);animation:rise .4s both}
.confetti{position:fixed;width:9px;height:14px;pointer-events:none;z-index:9}

@keyframes ticker{to{transform:translateX(-50%)}}
@keyframes drop{from{opacity:0;transform:translateY(-60px) rotate(-20deg)}}
@keyframes foil{from{background-position:200% 0}to{background-position:-50% 0}}
@keyframes scan{from{top:0}to{top:calc(100% - 4px)}}
@keyframes slam{from{opacity:0;transform:translate(-50%,0) rotate(-14deg) scale(3)}}
@keyframes rise{from{opacity:0;transform:translateY(30px)}}
@keyframes pop{from{transform:scale(0)}}
@media(max-width:760px){main{grid-template-columns:minmax(0,1fr)}.panel{margin-top:0}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
</style>
</head>
<body data-kind="{{ result.kind if result }}">
<div class="glow" aria-hidden="true"></div>
<div class="ticker" aria-hidden="true"><span>{% for i in range(12) %}PEOPLE ANALYTICS &nbsp;●&nbsp; K-NEAREST NEIGHBOURS &nbsp;●&nbsp; {% endfor %}</span></div>
<header>
<h1 aria-label="Will they stay?">{% for ch in "Will they stay?" %}<i aria-hidden="true" class="{{ 'hi' if loop.index > 10 }}" style="animation-delay:{{ loop.index0 * 0.04 }}s">{{ ch if ch != ' ' else '&nbsp;'|safe }}</i>{% endfor %}</h1>
<p>Build a profile, scan the badge, see what the model predicts.</p>
</header>

<main>
<section class="stage" aria-label="Employee badge">
<div class="swing">
<div class="strap"></div><div class="clip"></div>
<div class="badge">
<small>EMPLOYEE ACCESS CARD</small>
<div class="face"><svg viewBox="0 0 64 64" aria-hidden="true"><circle cx="22" cy="24" r="3"/><circle cx="42" cy="24" r="3"/><path id="mouth" d="M20 44 Q32 44 44 44"/></svg></div>
<dl>{% for name in fields %}<dt>{{ labels.get(name, name) }}</dt><dd data-for="{{ name }}">{{ form[name] }}</dd>{% endfor %}</dl>
<div class="bars"></div>
<div class="laser"></div>
<div class="stamp {{ 'show' if result }}">{% if result %}{{ 'LEAVING' if result.kind == 'leave' else 'STAYING' }}{% endif %}</div>
</div>
</div>
</section>

<section class="panel">
<form method="post">
{% for name, options in fields.items() %}
<fieldset>
{% if name in sliders %}
{% set keys = options|list %}
<div class="row"><label for="{{ name }}">{{ labels.get(name, name) }}</label><output>{{ form[name] }}</output></div>
<input type="range" id="{{ name }}" name="{{ name }}" min="{{ keys|first }}" max="{{ keys|last }}" value="{{ form[name] }}">
{% else %}
<legend>{{ labels.get(name, name) }}</legend>
<div class="chips">{% for o in options %}<label><input type="radio" name="{{ name }}" value="{{ o }}" {% if form[name] == o %}checked{% endif %}><span>{{ o }}</span></label>{% endfor %}</div>
{% endif %}
</fieldset>
{% endfor %}
<button>Scan badge</button>
</form>

<div class="result" aria-live="polite" {% if not result %}hidden{% endif %}>
<h2 id="title">{{ result.title if result }}</h2>
<p id="note">{{ result.note if result }}</p>
<div id="scorebox" {% if not result or result.score is none %}hidden{% endif %}>
<div><span class="score" id="score">{{ result.score if result and result.score is not none else 0 }}%</span> leave score</div>
<div class="meter"><div id="bar" style="width:{{ result.score if result and result.score is not none else 0 }}%"></div></div>
</div>
<div id="votebox" {% if not result or not result.votes %}hidden{% endif %}>
<p id="votetext">{% if result and result.votes %}{{ result.votes.left }} of {{ result.votes.k }} nearest neighbours left{% endif %}</p>
<div class="votes" id="votes" aria-hidden="true">{% if result and result.votes %}{% for i in range(result.votes.k) %}<i class="{{ 'left' if i < result.votes.left }}"></i>{% endfor %}{% endif %}</div>
</div>
</div>
<ul class="history" aria-label="Recent scans"></ul>
</section>
</main>

<script>
const $ = s => document.querySelector(s);
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const form = $('form'), badge = $('.badge'), stamp = $('.stamp'), button = $('button');
let angle = 0, speed = calm ? 0 : 2.2;

// lanyard: a damped spring that gets a push on every change
(function swing() {
  speed += -angle * 0.012;
  speed *= 0.985;
  angle += speed * 0.25;
  $('.swing').style.transform = `rotate(${angle}deg)`;
  requestAnimationFrame(swing);
})();
const push = f => { if (!calm) speed += f; };

addEventListener('pointermove', e => {
  $('.glow').style.transform = `translate(${e.clientX}px,${e.clientY}px) translate(-50%,-50%)`;
  if (calm || e.pointerType !== 'mouse') return;
  const r = badge.getBoundingClientRect();
  const x = Math.max(-1, Math.min(1, (e.clientX - r.x - r.width / 2) / 400));
  const y = Math.max(-1, Math.min(1, (e.clientY - r.y - r.height / 2) / 400));
  badge.style.transform = `rotateY(${x * 18}deg) rotateX(${-y * 14}deg)`;
});

function setMouth(kind) {
  const curve = kind === 'stay' ? 54 : kind === 'leave' ? 34 : 44;
  $('#mouth').setAttribute('d', `M20 44 Q32 ${curve} 44 44`);
}
setMouth(document.body.dataset.kind);

form.addEventListener('input', e => {
  const {name, value} = e.target;
  $(`dd[data-for="${name}"]`).textContent = value;
  const out = e.target.closest('fieldset').querySelector('output');
  if (out) out.textContent = value;
  // the old verdict no longer matches the profile
  document.body.dataset.kind = '';
  stamp.classList.remove('show');
  $('.result').hidden = true;
  setMouth('');
  push(name === 'Age' || name === 'JoiningYear' ? 0.15 : 0.9);
});

function confetti() {
  if (calm) return;
  for (let i = 0; i < 90; i++) {
    const p = document.createElement('i');
    p.className = 'confetti';
    p.style.cssText = `left:${Math.random() * 100}vw;top:-20px;background:hsl(${Math.random() * 360} 90% 65%)`;
    document.body.append(p);
    p.animate([{transform: 'none'}, {transform: `translate(${Math.random() * 200 - 100}px,105vh) rotate(${Math.random() * 900}deg)`}],
      {duration: 1500 + Math.random() * 1500, easing: 'ease-in'}).onfinish = () => p.remove();
  }
}

function show(r, profile) {
  document.body.dataset.kind = r.kind;
  setMouth(r.kind);
  stamp.textContent = r.kind === 'leave' ? 'LEAVING' : 'STAYING';
  stamp.classList.add('show');
  $('.result').hidden = false;
  $('#title').textContent = r.title;
  $('#note').textContent = r.note;

  $('#scorebox').hidden = r.score === null;
  if (r.score !== null) {
    $('#bar').style.width = '0';
    requestAnimationFrame(() => requestAnimationFrame(() => $('#bar').style.width = r.score + '%'));
    const start = performance.now();
    (function count(now) {
      const p = calm ? 1 : Math.max(0, Math.min((now - start) / 1200, 1));
      $('#score').textContent = Math.round(r.score * p) + '%';
      if (p < 1) requestAnimationFrame(count);
    })(start);
  }

  $('#votebox').hidden = !r.votes;
  $('#votes').replaceChildren();
  if (r.votes) {
    $('#votetext').textContent = `${r.votes.left} of ${r.votes.k} nearest neighbours left`;
    for (let i = 0; i < r.votes.k; i++) {
      const dot = document.createElement('i');
      if (i < r.votes.left) dot.className = 'left';
      dot.style.animationDelay = i * 0.08 + 's';
      $('#votes').append(dot);
    }
  }

  const item = document.createElement('li');
  item.textContent = `${r.kind.toUpperCase()}  ${r.score === null ? '' : r.score + '%'}  · ${profile}`;
  $('.history').prepend(item);
  while ($('.history').children.length > 4) $('.history').lastChild.remove();

  push(2.5);
  if (r.kind === 'stay') confetti();
}

form.addEventListener('submit', async e => {
  e.preventDefault();
  const data = new FormData(form);
  const profile = `${data.get('City')}, age ${data.get('Age')}, tier ${data.get('PaymentTier')}`;
  const controls = form.querySelectorAll('input, button');
  controls.forEach(c => c.disabled = true);
  button.textContent = 'Scanning…';
  stamp.classList.remove('show');
  badge.classList.add('busy');
  if (innerWidth <= 760) $(".stage").scrollIntoView({behavior: calm ? "auto" : "smooth"});
  try {
    const [res] = await Promise.all([
      fetch(location.href, {method: 'POST', body: data, headers: {'X-Requested-With': 'fetch'}}),
      new Promise(done => setTimeout(done, calm ? 0 : 1100))
    ]);
    const reply = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(reply.error || `Server replied with status ${res.status}`);
    show(reply, profile);
  } catch (err) {
    $('.result').hidden = false;
    $('#title').textContent = 'Scan failed';
    $('#note').textContent = err.message;
    $('#scorebox').hidden = $('#votebox').hidden = true;
  } finally {
    badge.classList.remove('busy');
    controls.forEach(c => c.disabled = false);
    button.textContent = 'Scan badge';
  }
});
</script>
</body>
</html>"""


def predict(row):
    # Models trained on a NumPy array have no column names, so use the FIELDS order.
    names = list(getattr(model, "feature_names_in_", []))
    if names:
        missing = [n for n in names if n not in row]
        if missing:
            raise ValueError(f"The model also needs these columns: {', '.join(missing)}")
        X = pd.DataFrame([row], columns=names)
    else:
        X = pd.DataFrame([row]).to_numpy()
    leaving = int(model.predict(X)[0]) == 1
    score = votes = None
    if hasattr(model, "predict_proba"):
        share = float(model.predict_proba(X)[0][list(model.classes_).index(1)])
        score = round(share * 100)
        # With uniform weights, the probability is the share of neighbours who left.
        if getattr(model, "weights", None) == "uniform" and model.n_neighbors <= 50:
            votes = {"k": model.n_neighbors, "left": round(share * model.n_neighbors)}
    return {
        "kind": "leave" if leaving else "stay",
        "title": "Likely to leave" if leaving else "Likely to stay",
        "note": "Consider a check-in conversation with this employee." if leaving
                else "The model sees a lower risk for this profile.",
        "score": score,
        "votes": votes,
    }


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    form = DEFAULTS
    if request.method == "POST":
        try:
            row = {n: opts[request.form[n]] for n, opts in FIELDS.items()}
        except KeyError:
            return "Invalid input", 400
        form = request.form
        try:
            result = predict(row)
        except Exception as e:
            app.logger.exception("Prediction failed")
            return jsonify(error=f"{type(e).__name__}: {e}"), 500
        if request.headers.get("X-Requested-With") == "fetch":
            return jsonify(result)
    return render_template_string(PAGE, fields=FIELDS, labels=LABELS, sliders=SLIDERS,
                                  form=form, result=result)


if __name__ == "__main__":
    print("Running the NEW badge page from:", os.path.abspath(__file__))
    app.run(host="127.0.0.1", port=7000, debug=True)
