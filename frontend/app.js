const $ = s => document.querySelector(s)
const colors = ['#00765f','#118da3','#ce641f','#5f8b88','#47647a']
const [green,cyan,orange] = colors
const num = (x,k=0)=> x==null || !Number.isFinite(x) ? '—' : x.toLocaleString('ru-RU',{maximumFractionDigits:k})
const pct = (n,d)=> d ? num(100*n/d,1)+'%' : '—'
const signed = n=> n==null?'—':(n>0?'+':'')+num(n)
const add = v=>v.reduce((a,b)=>a+b,0)
const range=(n,start=0)=>Array.from({length:n},(_,i)=>start+i)
const clamp=(n,l,h)=>Math.max(l,Math.min(h,n))
const day=86400000
let meta,first,end,startTest,stopTest,rev=0
const iso=i=>new Date(first+i*day).toISOString().slice(0,10)
const fmt=(i,full=false)=>iso(i).split('-').slice(full?0:1).reverse().join('.')
const idx=s=>(Date.parse(s)-first)/day
const cache=new Map()
async function read(name){
  if(cache.has(name)) return cache.get(name)
  const req=(async()=>{
    const r=await fetch('./v3/'+name+'.txt')
    if(!r.ok) throw Error('Missing slice '+name)
    const bytes=Uint8Array.from(atob(await r.text()),c=>c.charCodeAt(0))
    const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))
    return new Response(stream).json()
  })()
  if(cache.size>=18) cache.delete(cache.keys().next().value)
  cache.set(name,req)
  try{return await req}catch(e){cache.delete(name);throw e}
}
const state={mode:0,page:0,period:28,group:'all',view:0,h:7,method:'auto',target:'incoming',capacity:24,simCap:24,wait:1,share:100,track:'A',places:20,unit:0,eff:0,extra:0,choice:'HF',week:0}
const S=state
const sections=[['Обзор','Прогноз','Эффективность'],['Аналитика','Прогнозирование','Приоритет заявок','Симуляция и экономика']]
const targets={incoming:'Новые заявки',total:'Все открытые',fresh:'Открытые до 14 дней',ordinary:'Остальные отмены',night:'Ночные отмены',done:'Завершения'}
const methodNames={last:'Последний период',avg7:'Среднее за неделю',avg28:'Среднее за 28 дней',season:'Недельная сезонность',weekday4:'По дням недели за месяц',flat:'Повтор последнего дня',holt:'Хольт и Уинтерс',due:'По сроку 02:00',balance14:'Баланс PROPER · 14 дней',balance56:'Баланс PROPER · 56 дней',identity:'Средний баланс',no_rule:'Без ночного срока',chronos:'Chronos',hybrid:'Гибридный баланс',correct:'Коррекция ошибок Chronos',blend:'Взвешенный ансамбль'}
const groupNames={all:'Все управления',...Object.fromEntries(range(6,1).map(n=>[n,'УП '+n]))}
const trackNames={A:'Основная модель',B:'Экспериментальная модель'}
const trackTip='Учитывает повторные обращения, часть которых возникает после контакта с менеджером. Используется для диагностики'
const pitfall=()=>S.track==='B'?`<div class="hint">${trackTip}.</div>`:''
const label=(name,field)=>`<label>${name}${field}</label>`
function select(k,list,value=S[k],aria=''){
  const pairs=Array.isArray(list)?list:Object.entries(list)
  return `<select data-key="${k}" ${aria?`aria-label="${aria}"`:''}>${pairs.map(([a,t])=>`<option value="${a}" ${String(value)===String(a)?'selected':''}>${t}</option>`).join('')}</select>`
}
const pick=(title,k,list,value)=>label(title,select(k,list,value))
const input=(k,max=500)=>`<input data-key="${k}" type="number" value="${S[k]}" min="0" max="${max}" step="1" inputmode="numeric">`
const buttons=(k,titles,active=S[k])=>titles.map((txt,i)=>`<button data-key="${k}" data-value="${i}" aria-pressed="${active===i}" class="${active===i?'on':''}">${txt}</button>`).join('')
const switcher=(k,t)=>`<div class="switch">${buttons(k,t)}</div>`
function dateField(k,lo,hi,title='Дата'){
  const at=clamp(S[k],lo,hi)
  const month=iso(at).slice(0,7)
  const days=range(hi-lo+1,lo)
  const months=[...new Set(days.map(d=>iso(d).slice(0,7)))].map(m=>[m,new Date(m+'-01').toLocaleDateString('ru-RU',{month:'short',year:'numeric',timeZone:'UTC'}).replace(' г.','')])
  const dates=days.filter(d=>iso(d).startsWith(month)).map(d=>[d,iso(d).slice(-2)])
  return `<div class="calendar"><div class="datelabel">${title}</div><div class="date" data-min="${lo}" data-max="${hi}">${select(k,dates,at,'День')}${select(k+'Month',months,month,'Месяц и год')}</div></div>`
}
const heading=(title,txt,f='')=>`<div class="heading"><div><h1>${title}</h1>${txt?`<p>${txt}</p>`:''}</div><div class="filters">${f}</div></div>`
const keys=items=>`<div class="keys">${items.map(([name,c])=>`<span><i style="background:${c}"></i>${name}</span>`).join('')}</div>`
const kpis=items=>`<div class="kpis" style="--cols:${items.length}">${items.map(([name,value,c])=>`<div class="kpi"><small>${name}</small><b class="${c||''}">${value}</b></div>`).join('')}</div>`
const note=s=>`<p class="note">${s}</p>`
const block=(title,inner,right='')=>`<section><div class="title"><h2>${title}</h2>${right}</div>${inner}</section>`
const detail=(title,inner,id='')=>`<details data-id="${id||title}"><summary>${title}</summary>${inner}</details>`
const grid=(a,b)=>`<div class="grid">${a}${b}</div>`
function table(cols,rows,highlight=-1){
  return `<div class="scroll"><table><thead><tr>${cols.map(c=>`<th>${c}</th>`).join('')}</tr></thead><tbody>${rows.map((r,i)=>`<tr class="${i===highlight?'active':''}">${r.map(c=>`<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`
}
const bar=(name,n,max,txt=num(n),c=green,tall=false)=>`<div class="bar${tall?' tall':''}"><span>${name}</span><i><em style="width:${max?clamp(100*n/max,0,100):0}%;background:${c}"></em></i><b>${txt}</b></div>`
let graphs=[]
function plot(labels,lines,options={}){
  const id=graphs.push({labels,lines,options})-1
  return `<div class="graph" data-plot="${id}"></div>`
}
function draw(el){
  const chart=graphs[+el.dataset.plot]
  if(!chart)return
  const {labels,lines,options:o}=chart
  const W=el.clientWidth,H=W<540?220:W>1100?310:265, L=W<540?34:47,R=W-19,T=19,B=H-32
  if(W<100)return
  const n=labels.length
  const max=Math.max(1,...lines.flatMap(l=>l.values).filter(Number.isFinite),...(o.band?o.band[1]:[]))
  const unit=10**Math.floor(Math.log10(max/4))/2,tick=Math.max(1,Math.ceil(max/(4*unit))*unit),ceiling=tick*4
  const x=i=>n===1?(R+L)/2:L+i*(R-L)/(n-1)
  const y=v=>B-v*(B-T)/ceiling
  const path=arr=>arr.map(([i,v],j)=>(j?'L':'M')+x(i).toFixed(2)+' '+y(v).toFixed(2)).join(' ')
  let svg=`<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${lines.map(z=>z.label).join(', ')}">`
  if(o.boundary!=null){
    const a=x(o.boundary-.5)
    svg+=`<rect x="${a}" width="${R-a}" y="${T}" height="${B-T}" fill="#eef8f5"/><path d="M${a} ${T}V${B}" stroke="#7c9997" stroke-dasharray="4 4"/>`
  }
  for(let j=0;j<=4;j++){
    const yy=y(j*tick)
    svg+=`<path d="M${L} ${yy}H${R}" stroke="#e2ebe7"/><text x="${L-8}" y="${yy+4}" text-anchor="end">${num(j*tick)}</text>`
  }
  const ticks=Math.min(n,Math.max(2,Math.floor((R-L)/78)+1))
  for(let j=0;j<ticks;j++){
    const i=Math.round((n-1)*j/Math.max(ticks-1,1))
    svg+=`<text x="${x(i)}" y="${B+23}" text-anchor="middle">${labels[i]}</text>`
  }
  if(o.band){
    const seq=range(n).filter(i=>Number.isFinite(o.band[0][i])&&Number.isFinite(o.band[1][i]))
    if(seq.length>1)svg+=`<path d="${path([...seq.map(i=>[i,o.band[0][i]]),...seq.reverse().map(i=>[i,o.band[1][i]])])}Z" fill="#a5dbdf" opacity=".52"/>`
    if(seq.length===1)svg+=`<path d="M${x(seq[0])} ${y(o.band[0][seq[0]])}V${y(o.band[1][seq[0]])}" stroke="#a5dbdf" stroke-width="9"/>`
  }
  for(const line of lines){
    const seq=range(n).filter(i=>Number.isFinite(line.values[i]))
    if(!seq.length)continue
    const curve=path(seq.map(i=>[i,line.values[i]]))
    if(line.fill)svg+=`<path d="${curve}L${x(seq.at(-1))} ${B}H${x(seq[0])}Z" fill="${line.color}" opacity=".07"/>`
    if(!line.onlyDot)svg+=`<path d="${curve}" stroke="${line.color}" stroke-width="${line.dash?1.8:2.6}" fill="none" stroke-linejoin="round" ${line.dash?'stroke-dasharray="6 5"':''}/>`
    if(!line.dash)for(const i of (seq.length<=15?seq:[seq.at(-1)]))svg+=`<circle cx="${x(i)}" cy="${y(line.values[i])}" r="3.7" fill="${line.color}" stroke="white" stroke-width="1.3"/>`
  }
  if(o.mark!=null)svg+=`<path d="M${x(o.mark)} ${T}V${B}" stroke="#b04e14" stroke-dasharray="3 3"/>`
  el.innerHTML=svg+`<path class="cursor" stroke="#749794" visibility="hidden"/></svg><output hidden></output>`
  const tip=el.querySelector('output'),cursor=el.querySelector('path:last-child')
  el.onpointermove=el.onpointerdown=e=>{
    const i=clamp(Math.round((e.clientX-el.getBoundingClientRect().left-L)*(n-1)/(R-L)),0,n-1)
    cursor.setAttribute('visibility','visible');cursor.setAttribute('d',`M${x(i)} ${T}V${B}`)
    tip.innerHTML=`<b>${o.prefix||''}${labels[i]}</b>`+lines.filter(z=>z.values[i]!=null&&i!==z.skip).map(z=>`<br>${z.label} · ${num(z.values[i],1)}`).join('')+(o.band&&o.band[0][i]!=null?`<br>Диапазон · ${num(o.band[0][i],1)}–${num(o.band[1][i],1)}`:'')
    tip.hidden=false;tip.style.left=clamp(x(i)+8,0,W-tip.offsetWidth)+'px'
  }
  el.onpointerleave=()=>{tip.hidden=true;cursor.setAttribute('visibility','hidden')}
}
const line=(label,values,color,fill=false,dash=false)=>({label,values,color,fill,dash})
const legend=lines=>keys(lines.map(l=>[l.label,l.color]))
const ages=['До 1 суток','1–3 суток','3–7 суток','7–14 суток','14–30 суток','30–90 суток','90–350 суток','350 и более']
const bands=[0,1,3,7,14,30,90,350]
function ageChart(a,i){
  const counts=bands.map(b=>a['d'+b][i])
  return block('Возраст открытых',counts.map((v,j)=>bar(ages[j],v,Math.max(...counts),num(v),j<4?cyan:green)).join(''),'<small>сутки</small>')
}
const csvButton='<button class="export" data-export>Скачать CSV</button>'
let csv=[]
async function overview(){
  const advanced=!!S.mode,view=advanced?S.view:0
  const group=advanced&&view!==3?S.group:'all'
  const a=await read(group),i=S.date+1
  const dates=range(Math.min(i,S.period),Math.max(1,i-S.period+1))
  const labels=dates.map(d=>fmt(d-1))
  const period=k=>add(dates.map(d=>a[k][d]))
  const delta=i>=8?a.total[i]-a.total[i-7]:null
  const filters=dateField('date',0,end-1)+pick('Период','period',{7:'7 дней',28:'28 дней',90:'90 дней',493:'Весь период'})+
    (advanced&&view!==3?pick('Управление','group',groupNames):'')
  const research='<p class="research">Интерактивный стенд команды PROPER к исследованию <strong>«Деньги или вовлечённость?»</strong> · прогноз потока и отбор по расширенной модели Т-Авто</p>'
  const head=heading(advanced?'Аналитика':'Обзор заявок',advanced?'':`На конец дня ${fmt(i-1,true)} · все управления`,filters)+
    (advanced?switcher('view',['Динамика','Возраст','Отмены','Управления','Повторные обращения']):research)
  const span=`${labels[0]} — ${labels.at(-1)}`
  const trend=(k,c,fill=false)=>line(targets[k]||'Повторные',dates.map(d=>a[k][d]),c,fill)
  const lines=[trend('total',green,true),trend('fresh',cyan)]
  const sketch=(title,ls)=>block(title,plot(labels,ls),legend(ls))
  csv=[['Дата','Новые','Открытые','До 14 дней','Завершения','Ночные отмены','Другие отмены','Повторные'],...dates.map(d=>[iso(d-1),...['incoming','total','fresh','done','night','ordinary','repeats'].map(k=>a[k][d])])]
  let body
  if(view===0){
    if(!advanced)body=kpis([['Открыты на конец дня',num(a.total[i])],['Моложе 14 дней',num(a.fresh[i])],[i<7?'Новые с начала':'Новые за 7 дней',num(add(a.incoming.slice(Math.max(1,i-6),i+1)))],['Изменение открытых за 7 дней',signed(delta)]])
      +grid(sketch('Сколько заявок открыто',lines),ageChart(a,i))
    if(advanced){
      const exits=line('Все выходы',dates.map(d=>a.done[d]+a.night[d]+a.ordinary[d]),orange)
      const changes=dates.map(d=>a.total[d]-a.total[d-1])
      body=kpis([['Новые за период',num(period('incoming'))],['Вышли из запаса',num(add(exits.values))],['Баланс',signed(add(changes))]])+
        grid(sketch('Поступления и выходы',[trend('incoming',green,true),exits]),block('Причины выхода',
          ['done','ordinary','night'].map((k,j)=>bar(targets[k],period(k),add(exits.values),num(period(k)),colors[j])).join('')+
          note('Выходом считаем регистрацию завершения или отмены. Остаток показан на конец каждого дня.'),'<small>'+span+'</small>'))+
          sketch('Открытые к концу дня',lines)
    }
  }else if(view===1){
    const old=line('От 14 дней',dates.map(d=>a.total[d]-a.fresh[d]),green)
    body=grid(sketch('Как меняется состав',[lines[1],old]),ageChart(a,i))+note('Возраст считаем от создания записи. Из открытого статуса нельзя узнать, был ли звонок.')
    csv=[['Дата',...ages],...dates.map(d=>[iso(d-1),...bands.map(b=>a['d'+b][d])])]
  }else if(view===2){
    const peaks=[...dates].filter(d=>a.ordinary[d]).sort((l,r)=>a.ordinary[r]-a.ordinary[l]).slice(0,5)
    body=kpis([['Отмены за период',num(period('ordinary')+period('night'))],['По сроку в 02:00',num(period('night'))],['Остальные',num(period('ordinary'))]])+
      grid(sketch('Отмены по дням',[trend('ordinary',green),trend('night',orange)]),block('Дни с максимумом отмен',peaks.map(d=>bar(fmt(d-1,true),a.ordinary[d],a.ordinary[peaks[0]],num(a.ordinary[d]),orange)).join('')+note('Без ночного регламента. По всплеску нельзя установить причину отмен.')))
  }else if(view===3){
    const groups=await Promise.all(range(6,1).map(g=>read(String(g))))
    const rows=groups.map((x,j)=>['УП '+(j+1),add(dates.map(d=>x.incoming[d])),x.total[i],x.fresh[i],add(dates.map(d=>x.done[d]))])
    csv=[['Управление','Новые','Открыты','До 14 дней','Завершены'],...rows]
    body=block('Новые заявки по управлениям',rows.map((r,j)=>bar(r[0],r[1],Math.max(...rows.map(v=>v[1])),num(r[1]),j===5?cyan:green)).join('')+note('УП 6 включает повторные попытки связи. Состав заявок различается, поэтому это не рейтинг сотрудников.'),`<small>${span}</small>`)+detail('Показатели по управлениям',table(csv[0],rows))
  }else{
    body=kpis([['Все новые заявки',num(period('incoming'))],['Повторные',num(period('repeats'))],['Доля повторных',pct(period('repeats'),period('incoming'))]])+sketch('Заявки от новых и вернувшихся клиентов',[line('Первые в истории',dates.map(d=>a.incoming[d]-a.repeats[d]),green),trend('repeats',cyan)])+note('Повторная заявка означает новую запись уже встречавшегося клиента. Это не число повторных звонков.')
  }
  return head+body+(advanced?`<div class="row">${csvButton}<small>На графике ${span} · ${groupNames[group]}</small></div>`:'')
}
function allocate(weights,budget){
  const total=add(weights)
  const ideal=weights.map(v=>budget*(total?v/total:1/weights.length))
  const counts=ideal.map(Math.floor)
  const order=range(ideal.length).sort((a,b)=>(ideal[b]-counts[b])-(ideal[a]-counts[a]))
  for(const i of order.slice(0,budget-add(counts)))counts[i]++
  return counts
}
// For each lead day use only past errors whose actual was known at the selected midnight.
// Do not sum daily quantiles. The forecast total uses its own precomputed interval.
function dailyBand(series,obs,at,h,n){
  const bands=[Array(n).fill(null),Array(n).fill(null)]
  for(let j=0;j<h;j++){
    const errors=[]
    for(let q=Math.max(1,at-j-56);q<at-j;q++){
      if(series.path[q][j]!=null)errors.push(obs[q+j+1]-series.path[q][j]/100)
    }
    errors.sort((a,b)=>a-b)
    if(errors.length<28)return null
    for(const [side,p] of [[0,.1],[1,.9]]){
      const pos=(errors.length-1)*p,k=Math.floor(pos),u=pos-k
      const quantile=errors[k]*(1-u)+errors[Math.ceil(pos)]*u
      bands[side].push(Math.max(0,series.path[at][j]/100+quantile))
    }
  }
  return bands
}
function performance(panel,at,h,selected){
  const series=panel.series
  const rows=Object.keys(series).filter(m=>series[m].v[at]!=null).map(m=>{
    const err=series[m].error.slice(Math.max(1,at-h-55),at-h+1).filter(e=>e!=null)
    return [methodNames[m],num(series[m].v[at]/100,2),err.length,err.length?num(add(err.map(Math.abs))/err.length/100,2):'—',err.length?num(Math.sqrt(add(err.map(x=>x*x))/err.length)/100,2):'—',m]
  })
  return detail('Сравнить прогнозы и ошибки',table(['Метод','Прогноз','Срезы','Средняя ошибка по модулю','RMSE'],rows.map(r=>r.slice(0,-1)),rows.findIndex(r=>r.at(-1)===selected))+note('Последние 56 доступных срезов с известным исходом. Автовыбор минимизирует среднюю абсолютную ошибку при наличии 28 наблюдений. До этого берём первый доступный базовый метод. Контрольные модели без срока и среднего баланса исключены из автовыбора.')+note('У ансамбля до 28 завершённых пар веса равны. Затем доли подбираются по прошлым ошибкам с шагом 5%. Это пересчёт по датам, а не фиксированные веса архивного эксперимента.'))
}
async function forecasting(){
  const advanced=!!S.mode,h=S.h,k=advanced?S.target:'incoming',g=advanced?S.group:'all',i=S.origin
  const [panel,a]=await Promise.all([read(`${g}-${k}-${h}`),read(g)])
  const methods=Object.keys(panel.series).filter(m=>panel.series[m].v[i]!=null)
  if(advanced&&!methods.includes(S.method))S.method='auto'
  const m=advanced&&S.method!=='auto'?S.method:panel.best[i]
  const s=panel.series[m],value=s.v[i]/100
  const slots=S.capacity*h,excess=slots-Math.round(value)
  const horizon=pick('Прогноз на','h',[[1,'1 день'],[3,'3 дня'],[7,'7 дней'],[14,'14 дней'],...(advanced?[[30,'30 дней']]:[])])
  const base=dateField('origin',1,end)+horizon+(k==='incoming'?label('Контактов в день',input('capacity')):'')
  const more=advanced?`<div class="filters">${pick('Показатель','target',targets)}${pick('Управление','group',groupNames)}${pick('Метод','method',[['auto','Автоматически'],...methods.map(j=>[j,methodNames[j]])])}</div>`:''
  const title=heading(advanced?'Прогнозирование':'Хватит ли контактов?',`С ${fmt(i,true)} по ${fmt(i+h-1,true)} · прогноз на начало первого дня`,base)+more
  const interval=s.lo[i]==null?'—':num(s.lo[i]/100,1)+' – '+num(s.hi[i]/100,1)
  const fact=panel.fact[i]
  const badges=k==='incoming'?kpis([['Ожидается заявок',num(value)],['Доступно контактов',num(slots)],[excess<0?'Не хватает контактов':'Запас контактов',num(Math.abs(excess)),excess<0?'warn':'good']]):
    kpis([['Прогноз',num(value,1)],['Диапазон 80%',interval],['Факт на горизонте',fact==null?'—':num(fact/100)]])
  const incoming=k==='incoming',isStock=['total','fresh'].includes(k)
  const n=Math.min(21,i),len=n+h
  const hist=range(n,i-n+1)
  
  const actual=incoming?hist.map(d=>a[k][d]):hist.map(d=>isStock?a[k][d]:d<h?null:add(a[k].slice(d-h+1,d+1)))
  const labels=hist.map(d=>fmt(d-1)).concat(range(h,i).map(d=>fmt(d)))
  const path=incoming?s.path[i].map(v=>v/100):[...Array(h-1).fill(null),value]
  const lines=[line('История',actual,green,true),{...line('Прогноз',Array(n-1).fill(null).concat([actual.at(-1)],path),cyan),skip:n-1,onlyDot:!incoming&&h>1}]
  if(incoming)lines.push(line('Контакты',Array(len).fill(S.capacity),orange,false,true))
  const band=incoming&&h>1?dailyBand(s,a.incoming,i,h,n):s.lo[i]!=null?[s.lo,s.hi].map(b=>[...Array(n).fill(null),b[i]/100]):null
  const methodLine=advanced?note(`${methodNames[m]}${m==='blend'?(panel.trained[i]?' · вес базового метода '+panel.weight[i]+'%':' · фиксированные веса 50/50'):''}${k==='incoming'&&fact!=null?' · факт '+num(fact/100):''}`):''
  const extra=incoming&&interval!=='—'?`<span class="chip">За весь период · ${interval} заявок (80%)</span>`:''
  const labelText=incoming?'Поступления по дням':isStock?'Остаток к концу периода':`Количество за ${h} дн.`
  const graph=block(labelText,plot(labels,lines,{boundary:n,band})+`<div class="row">${extra}${methodLine}</div>`+
      (incoming?note('Сценарий с одним контактом на новую заявку. Число звонков неизвестно.'):note(`Последняя точка — прогноз на конец ${fmt(i+h-1,true)}. История показана по дням.`)),legend(band?[...lines,line('Диапазон 80%',[],'#8bc9cf')]:lines))
  let schedule=''
  if(incoming){
    const plan=allocate(path,slots)
    const rows=path.map((v,j)=>[fmt(i+j,true),num(v,1),S.capacity,plan[j]])
    schedule=detail('Как распределить контакты по дням',table(['Дата','Заявки','Поровну','По прогнозу'],rows)+note('Общий лимит сохранён. Перераспределение возможно при гибком графике.'))
    csv=[['Дата','Ожидается','Поровну','По прогнозу'],...path.map((v,j)=>[iso(i+j),v,S.capacity,plan[j]])]
  }else csv=[['Дата прогноза','Последний день','Показатель','Метод','Прогноз','Факт'],[iso(i),iso(i+h-1),targets[k],methodNames[m],value,fact==null?'':fact/100]]
  return title+badges+graph+schedule+(advanced?performance(panel,i,h,m)+csvButton:'')
}
async function priority(){
  const data=await read('rank'+S.track)
  const values=data[S.rankDay-startTest]
  const total=add(values.map(r=>r[0]))
  const limits=[0]
  const rows=values.map(([n,v,hits])=>{
    const a=limits.at(-1)
    limits.push(a+n)
    return [`${a+1}–${a+n}`,n,v,hits]
  })
  const limit=limits.reduce((a,b)=>Math.abs(a-S.places)<=Math.abs(b-S.places)?a:b)
  let current=0
  const filtered=rows.map(([rank,n,p,hits])=>{
    current+=n
    return [rank,n,`<div class="probability"><span class="prob"><i style="width:${p*100}%"></i></span><span>${num(100*p,1)}%</span></div>`,hits,current<=limit?'В отборе':'—']
  })
  const chosen=rows.slice(0,limits.indexOf(limit))
  const sum=add(chosen.map(r=>r[1]*r[2]))
  const filters=dateField('rankDay',startTest,stopTest,'Поступили')+pick('Распределить мест','places',limits.map(v=>[v,v]),limit)+pick('Оценка','track',trackNames)
  csv=[['Места','Заявки','Средняя оценка','Завершены','В отборе'],...rows.map(([k,n,p,hits],j)=>[k,n,p,hits,limits[j+1]<=limit?1:0])]
  return heading('Приоритет заявок','По вероятности завершения в течение 14 суток',filters)+pitfall()+
    kpis([['Отобрано',`${limit} из ${total}`],['Ожидается завершений',num(sum,1)],['Завершились за 14 дней',num(add(chosen.map(r=>r[3])))]])+
    block('Ранжирование за день',table(['Места','Заявки','Средняя вероятность','Завершились','Статус'],filtered)+
      note('Показаны группы минимум по пять записей. Число мест меняется по границам групп. Факт используется только для проверки.'),csvButton)+
      detail('Как читать оценки',note('Эталонные оценки CatBoost за 3 августа — 22 октября 2026 г. Основная модель откалибрована до начала проверки. При равной оценке выше стоит более ранняя заявка, затем используется стабильный порядок идентификаторов. Сведения о конкретных клиентах скрыты.'))
}
const strategyNames={S1:'По поступлению',S2:'По баллам',S3:'План по истории + логит',S4:'По вероятности завершения',S5:'План по истории + приоритет',S6:'Прогноз + приоритет',HF:'Прогноз + по поступлению',CA:'Chronos + приоритет',R:'Случайный порядок',B:'По оценке · эксперимент',HB:'Прогноз · эксперимент'}
function economic(codes,selected,results){
  const diff=results[selected][0]-results.S1[0]
  const net=diff*S.eff/100*S.unit-S.extra
  const threshold=diff*S.unit>0?100*S.extra/(diff*S.unit):null
  return detail('Оценить экономический эффект',
    `<div class="filters">${pick('Сравнить с порядком поступления','choice',codes.filter(c=>c!=='S1').map(k=>[k,strategyNames[k]]),selected)}${label('Вклад одного завершения, ₽',input('unit',10000000))}${label('Доля влияния, %',input('eff',100))}${label('Затраты за период, ₽',input('extra',100000000))}</div>`+
    `<p class="totals">Разница в охвате <b>${signed(diff)}</b> &nbsp;·&nbsp; Условный результат <b>${num(net,2)} ₽</b></p>`+
    note('Разница в охвате × предполагаемая доля влияния × вклад одного завершения − затраты. Влияние контакта на исход не измерялось.')+
    note(threshold==null?'Положительный эффект при этих параметрах не достигается.':threshold>100?'При заданных затратах достичь окупаемости нельзя.':`Порог окупаемости — ${num(threshold,2)}% влияния.`),'economy')
}
async function simulation(){
  const advanced=!!S.mode,wait=advanced?S.wait:1,batch=wait===0
  const grid=await read('sim'+wait)
  const cap=Math.floor(S.simCap*(advanced?S.share:100)/100)
  const results=grid[cap]
  const diagnostic=advanced&&S.track==='B'
  const codes=(diagnostic?['S1','S4','B','HF','HB']:['S1','S4','S6','HF']).filter(c=>results[c])
  const list=(advanced?Object.keys(results).filter(c=>diagnostic||!['B','HB'].includes(c)):codes)
  const sorted=[...codes].sort((a,b)=>results[b][0]-results[a][0])
  const winner=sorted[0],base=results.S1[0],best=results[winner][0]
  const many=sorted.filter(k=>results[k][0]===best).length
  const title=diagnostic?'Диагностика · без рекомендации':many===codes.length?'Одинаковый охват':many>1?'Лидеры по охвату · '+many:strategyNames[winner]
  const slider=label(`Контактов в день · ${S.simCap}`,`<input type="range" data-key="simCap" min="0" max="60" value="${S.simCap}">`)
  const controls=advanced?pick('Режим','wait',[[0,'Отбор за день'],[1,'Очередь · 1 день'],[2,'Очередь · 2 дня'],[3,'Очередь · 3 дня'],[7,'Очередь · 7 дней']])+pick('Оценка','track',trackNames):''
  const headingText=advanced?(batch?'Сравниваем все поступления дня сразу, без ожидания и выбытия.':'Отбираем поступившие заявки, которые ещё открыты и не превысили срок ожидания.'):`Очередь с ожиданием до ${wait} дня · 3 августа — 22 октября 2026`
  const header=heading(advanced?'Симуляция и экономика':'Эффективность',headingText,slider+controls)
  const settings=advanced?detail('Доступные ресурсы',`<div class="filters">${pick('Доля ресурсов','share',[[100,'100%'],[75,'75%'],[50,'50%'],[25,'25%']])}${pick('Мест в полную неделю','simCap',range(61).map(j=>[j,j*7]))}</div>`+note(`Доступно ${cap} в день в среднем · ${cap*7} в полную неделю · ${cap*81} за период. Дневной лимит после применения доли округляется вниз.`),'resource'):''
  const bars=codes.map((k,j)=>{
    const [hits,served]=results[k]
    const diff=hits-base
    return bar(strategyNames[k],hits,315,`${hits} · ${pct(hits,315)}${k==='S1'?'':` (${signed(diff)})`}`,colors[j],true)
  }).join('')
  const lines=codes.map((code,j)=>line(strategyNames[code],grid.map(z=>z[code][0]),colors[j]))
  const plot2=block('Охват при разном числе контактов',plot(range(61).map(String),lines,{mark:cap,prefix:'Мест в день · '})+
    note('По горизонтали — контакты в день. По вертикали — охваченные завершения из 315.'),legend(lines))
  const chosen=list.includes(S.choice)&&S.choice!=='S1'?S.choice:list.find(c=>c!=='S1')
  const rows=list.map(k=>[strategyNames[k],results[k][1],results[k][0],pct(results[k][0],315),signed(results[k][0]-base),...(!batch&&cap===24?[...results[k].slice(2)]:[])])
  const cols=['Вариант','Отобрано','С исходом','Охват','Разница',...(!batch&&cap===24?['Ожидание, ч','Закрылись','Истёк срок','Осталось']:[])]
  csv=[cols,...rows]
  return header+settings+(advanced?pitfall():'')+
    kpis([[diagnostic?'Максимум в сравнении':'Охвачено при лучшем результате',`${best} из 315`],['Обработано в этом варианте',num(results[winner][1])],['Охват успешных заявок',pct(best,315)],['К порядку поступления',signed(best-base)]])+
    block('Сколько успешных заявок попало в отбор',bars+
      note('Успех — зарегистрированное завершение за 14 дней. В скобках разница с отбором по поступлению. Это историческое сравнение, без оценки дополнительных продаж.'),`<span class="chip">${title}</span>`)+
    (advanced?detail('Все стратегии и использование мест',table(cols,rows)+csvButton+note('3 805 поступлений, 315 завершений за 14 дней. В строках с прогнозом меняется распределение мест между днями. Суммарный бюджет сохраняется. Очередь обслуживается с 09:00 до 17:00. Показатели времени доступны для 24 мест в день.')):'')+plot2+
    economic(list,chosen,results)+(advanced?detail('Почему результаты меняются',note('В отборе за день порядок можно составить сразу по всем заявкам. В очереди часть записей закрывается до контакта. Через сутки открыты 314 из 315 будущих успешных заявок и 2 085 из 3 490 остальных. Это меняет состав доступных кандидатов. При коротком ожидании раньше истекает и допустимый срок. Веса прогноза для исходной симуляции зафиксированы до её начала.')):'')
}
function exportCSV(){
  const quote=v=>'"'+String(v).replaceAll('"','""')+'"'
  const url=URL.createObjectURL(new Blob(['\ufeff'+csv.map(r=>r.map(quote).join(';')).join('\r\n')],{type:'text/csv;charset=utf-8'}))
  const a=document.createElement('a');a.href=url;a.download='PROPER-summary.csv';a.click()
  setTimeout(()=>URL.revokeObjectURL(url),1000)
}
let observer=new ResizeObserver(entries=>entries.forEach(({target})=>{if(target.isConnected)draw(target)}))
async function render(){
  const turn=++rev
  const main=$('#main'),open=[...document.querySelectorAll('details[open]')].map(d=>d.dataset.id)
  const focus=document.activeElement?.dataset.key
  const held=focus==='simCap'&&document.activeElement.type==='range'&&document.activeElement.isConnected?document.activeElement:null
  $('#mode').innerHTML=buttons('mode',['Базовый','Расширенный'])
  $('#nav').className=S.mode?'advanced':''
  $('#nav').innerHTML=buttons('page',sections[S.mode])
  const page=(S.mode?[overview,forecasting,priority,simulation]:[overview,forecasting,simulation])[S.page]
  graphs=[]
  try{
    const html=await page()
    if(turn!==rev)return
    observer.disconnect()
    if(held&&page===simulation&&main.contains(held)){
      // Don't detach the range control while pointer capture is active.
      const temp=document.createElement('template')
      temp.innerHTML=html
      const top=main.querySelector('.heading')
      while(top.nextSibling)top.nextSibling.remove()
      temp.content.querySelector('.heading').remove()
      held.parentNode.firstChild.data='Контактов в день · '+S.simCap
      top.after(temp.content)
    }else main.innerHTML=html
    document.querySelectorAll('details').forEach(d=>{d.open=open.includes(d.dataset.id)})

    if(focus&&focus!=='page'&&focus!=='mode')main.querySelector(`[data-key="${focus}"]`)?.focus({preventScroll:true})
    main.querySelectorAll('.graph').forEach(el=>observer.observe(el))
  }catch(e){
    if(turn!==rev)return
    main.innerHTML='<section>Не удалось получить сводку. <button data-retry>Повторить</button></section>'
    console.error(e)
  }
}
function change(k,value,node){
  if(k.endsWith('Month')){
    k=k.slice(0,-5)
    const month=idx(value+'-01'),next=new Date(first+month*day)
    next.setUTCMonth(next.getUTCMonth()+1)
    const d=node.closest('.date').dataset
    value=clamp(Math.min(idx(next.toISOString())-1,month+Number(iso(S[k]).slice(-2))-1),+d.min,+d.max)
  }
  if(typeof S[k]==='number')value=Number(value)
  if(k==='mode'&&S.mode===value)return
  if(k==='mode'){
    const old=S.page
    S.page=old<2?old:value?3:2
    S.track='A';S.method='auto';S.h=Math.min(14,S.h)
    S.choice='HF';S.target='incoming';S.group='all';S.view=0
  }
  S[k]=value
  render()
}
document.addEventListener('click',e=>{
  const b=e.target.closest('button')
  if(!b)return
  if(b.hasAttribute('data-export'))return exportCSV()
  if(b.hasAttribute('data-retry'))return boot()
  if(b.dataset.key)change(b.dataset.key,b.dataset.value,b)
})
document.addEventListener('input',e=>{
  const el=e.target
  if(el.type==='range')change(el.dataset.key,el.value,el)
})
document.addEventListener('change',e=>{
  const el=e.target
  if(!el.dataset.key||el.type==='range')return
  let v=el.value
  if(el.type==='number')v=clamp(Math.round(Number(v)||0),0,+el.max)
  change(el.dataset.key,v,el)
})
async function boot(){
  try{
    meta=await read('meta')
    first=Date.parse(meta.first);end=idx(meta.end)
    startTest=idx(meta.start);stopTest=idx(meta.stop)
    if(S.origin==null)Object.assign(S,{date:end-1,origin:end,rankDay:startTest})
    $('#period').textContent=`${num(meta.rows)} заявок · ${fmt(0,true)} — ${fmt(end-1,true)}`
    await render()
  }catch(e){
    $('#main').innerHTML='<section>Не удалось открыть данные. Нужен современный браузер. <button data-retry>Повторить</button></section>'
    console.error(e)
  }
}
boot()
