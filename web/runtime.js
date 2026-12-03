/* Row-major, batch-one float32-weight reference inference. */
(function (api) {
  if (typeof module !== "undefined") module.exports = api;
  else globalThis.Confluence = api;
})((() => {
  function step(model, input, previous) {
    const {Wx, Wh, bh, Wo, bo} = model;
    if (input.length !== Wx.length || previous.length !== bh.length) throw Error("Input or state width mismatch");
    const hidden = bh.map((bias, j) => {
      let sum = bias;
      for (let i=0; i<input.length; i++) sum += input[i]*Wx[i][j];
      for (let i=0; i<previous.length; i++) sum += previous[i]*Wh[i][j];
      return Math.tanh(sum);
    });
    const logits = bo.map((bias, j) => hidden.reduce((sum,v,i)=>sum+v*Wo[i][j],bias));
    const max = Math.max(...logits);
    const exps = logits.map(v=>Math.exp(v-max));
    const total = exps.reduce((a,b)=>a+b);
    return {hidden, logits, probabilities:exps.map(v=>v/total)};
  }
  return {step};
})());
