(() => {
  const byId = id => document.getElementById(id);
  const format = value => String(value).replace('-', '−');
  const controls = byId('network-controls');

  function evaluate() {
    const defense = byId('defense').valueAsNumber;
    const attack = byId('attack').valueAsNumber;
    const weight = byId('weight').valueAsNumber;
    const margin = Math.max(0, defense - attack);
    const risk = Math.max(0, attack - defense);
    const score = margin + risk * weight;

    byId('defense-label').textContent = defense + ' 枚';
    byId('attack-label').textContent = attack + ' 枚';
    byId('weight-label').textContent = format(weight);
    byId('defense-value').textContent = defense;
    byId('attack-value').textContent = attack;
    byId('edge-weight').textContent = format(weight);
    byId('margin-value').textContent = margin;
    byId('risk-value').textContent = risk;
    byId('score-value').textContent = format(score);
    const balance = margin ? '守りが ' + margin + ' 枚多い' :
      risk ? '攻めが ' + risk + ' 枚多い' : '守りと攻めが同数な';
    byId('balance').textContent = balance + 'ので、余裕は ' + margin + '、危険は ' + risk + ' です。';
    byId('equation').textContent =
      margin + ' × 1 ＋ ' + risk + ' × (' + format(weight) + ') ＝ ' + format(score) + ' 点';
  }

  controls.addEventListener('input', evaluate);
  controls.addEventListener('reset', () => requestAnimationFrame(evaluate));
  controls.hidden = false;
  evaluate();

  // 教材の学習例は図のスライダーと独立。守り 1 枚、攻め 3 枚に固定する。
  const risk = 2;
  const target = -8;
  const learningRate = 1 / 16;
  const history = byId('history');
  const learn = byId('learn');
  const progress = byId('progress');
  const initialMessage = progress.textContent;
  let weight = -2;

  learn.addEventListener('click', () => {
    const gradient = 2 * (risk * weight - target) * risk;
    weight -= learningRate * gradient;
    const prediction = risk * weight;
    const error = prediction - target;
    const step = history.rows.length;
    const row = history.insertRow();
    const heading = document.createElement('th');
    heading.scope = 'row';
    heading.textContent = step + ' 回';
    row.append(heading);
    row.insertCell().textContent = format(weight);
    row.insertCell().textContent = format(prediction) + ' 点';
    row.insertCell().textContent = error ** 2;
    progress.textContent = step + ' 回目の予測は ' + format(prediction) + ' 点です。目標まであと ' + error + ' 点です。';
    if (step === 4) {
      learn.disabled = true;
      progress.textContent += ' 4 回の更新で、目標との差は最初の 1/16 になりました。';
    }
  });
  byId('restart').addEventListener('click', () => {
    weight = -2;
    while (history.rows.length > 1) history.deleteRow(-1);
    progress.textContent = initialMessage;
    learn.disabled = false;
  });
  byId('training-controls').hidden = false;
})();
