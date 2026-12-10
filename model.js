const model = {
  mean: [11.890666666666666,59.53916666666667,49.816309999999994,10.363333333333333,2.2053333333333334,1.5726666666666667,7.009333333333333,0.31013101666666665],
  scale: [3.428806335868051,29.55807355425737,33.43894205489412,5.71792405996753,1.4768789915072782,1.259121210297969,3.2100746962579474,0.16625048080632146],
  coef: [0.7278897091733523,4.124154899828291,-4.630834263430757,-3.776842891950274,1.5979138195255518,1.1274706189110486,-1.2055523743779193,0.7288913508965557],
  intercept: -3.943864327248067
};
const keys = ["open_tasks","estimated_hours","logged_hours","days_left","blocked_tasks","scope_changes","team_size","past_delay_rate"];
function predict(values) {
  const score = keys.reduce((sum,key,i)=>sum + ((values[key]-model.mean[i])/model.scale[i])*model.coef[i],model.intercept);
  return score >= 0 ? 1/(1+Math.exp(-score)) : Math.exp(score)/(1+Math.exp(score));
}
const form = document.getElementById("form");
form.addEventListener("submit",event=>{
  event.preventDefault();
  const data = Object.fromEntries(new FormData(form));
  const values = Object.fromEntries(keys.map(key=>[key,Number(data[key])]));
  const error = document.getElementById("error");
  if(keys.some(key=>!Number.isFinite(values[key])) || values.blocked_tasks>values.open_tasks) {
    error.textContent="Заблокированных задач не может быть больше, чем открытых.";
    document.getElementById("result").hidden=true;
    return;
  }
  error.textContent="";
  const probability=predict(values);
  document.getElementById("probability").textContent=new Intl.NumberFormat("ru-RU",{style:"percent",maximumFractionDigits:1}).format(probability);
  document.getElementById("decision").textContent=probability>=.5?"Модель относит задачу к группе риска.":"Модель относит задачу к группе без повышенного риска.";
  document.getElementById("result").hidden=false;
});
