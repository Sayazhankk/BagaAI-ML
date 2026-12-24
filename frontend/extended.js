"use strict";
function setupExtended(data) {
  const select=(id,list)=>$(id).replaceChildren(...list.map(v=>new Option(v,v)));
  const unique=k=>[...new Set(data.rows.map(r=>r[k]))].sort((a,b)=>a.localeCompare(b,'kk'));
  select('#region',unique('city'));select('#item',unique('product'));
  $('#region').value='Алматы';$('#item').value='Картоп';
  $('#ahead').replaceChildren(...data.scores.map(s=>new Option(s.h+' апта',s.h)));
  $('#ahead').value='4';
  const table=(columns,rows)=>'<table class="tbl"><thead><tr>'+columns.map(v=>'<th>'+v+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
  $('#audit').innerHTML=table(['Апта','Оқыту жұбы','Тест','Соңғы баға MAPE','Модель MAPE','Қайта оқыту'],data.scores.map(s=>[s.h,nf(s.train),nf(s.test),nf(s.naive_mape,2)+'%',nf(s.mape,2)+'%',nf(s.refit)]));
  function draw(){
    const item=$('#item').value, region=$('#region').value, h=+$('#ahead').value;
    const rows=data.rows.filter(r=>r.product===item).sort((a,b)=>a.price-b.price);
    const r=rows.find(x=>x.city===region);
    const metrics=data.scores.find(s=>s.h===h);
    const date=new Date(Date.parse(data.latest)+7*h*86400000).toISOString().slice(0,10).split('-').reverse().join('.');
    $('#quotes').innerHTML=[['15.12.2026 · ₸ / '+r.unit,nf(r.price,1)],['Болжам · '+date,nf(r[h],2)+' ₸'],['Өзгеріс',nf(100*(r[h]/r.price-1),2)+'%'],['Тест қатесі · MAPE',nf(metrics.mape,2)+'%']].map(([a,b])=>'<div class="kpi"><span>'+a+'</span><b>'+b+'</b></div>').join('');
    $('#regionalRows').innerHTML=table(['Қала',item+' · ₸ / '+r.unit,'Болжам, ₸','Өзгеріс'],[r,...rows.filter(x=>x!==r)].map(x=>[x.city,nf(x.price,1),nf(x[h],2),nf(100*(x[h]/x.price-1),1)+'%']));
    $('#regionalRows').scrollTop=0;
    const annual=$('#series').value==='annual';
    $('#downloadSeries').href='/history-file/'+$('#series').value;
    const prices=data.annual.filter(a=>a.product===item).sort((a,b)=>a.year-b.year);
    if(annual){
      const top=Math.max(...prices.map(p=>p.kzt));
      $('#national').innerHTML='<h4>'+item+' · ₸ / '+r.unit+'</h4><div class="annual">'+prices.map(p=>'<div><small>'+nf(p.kzt)+'</small><i style="height:'+Math.round(135*p.kzt/top)+'px"></i><small>'+p.year+'</small></div>').join('')+'</div>';
      $('#desc').innerHTML='Ел бойынша орташа баға. 2010–2025 жылдары желтоқсан, 2026 жылы қараша көрсетілген. Дерегі жоқ жылдар қалдырылды. Айран мен сары майдың сипаттамалары өзгерген. <a target="_blank" rel="noopener" href="'+prices[0].source+'">aqqqulaq · ҰСБ ↗</a>';
    }else{
      $('#national').innerHTML='<canvas height="205"></canvas><div class="legend"></div>';
      lineChart($('#national canvas'),['food','cpi'].map((k,i)=>({color:PALETTE[i],points:data.monthly.map(m=>[Date.parse(m.date),m[k]])})),{xFmt:t=>new Date(t).getUTCFullYear(),yFmt:v=>nf(v)+'%'});
      legend($('#national .legend'),[['--c1','Азық-түлік'],['--c2','Жалпы инфляция']]);
      $('#desc').textContent='203 ай · 01.2010 – 11.2026. Өткен жылдың сол айымен салыстырғандағы өзгеріс. 2010–2022 жж. FAOSTAT индекстері, 2023 жылдан бастап ҰСБ.';
    }
  }
  for(const id of ['#region','#item','#ahead','#series']) $(id).onchange=draw;
  window.addEventListener('resize',()=>{if($('#extended.active') && $('#series').value==='monthly') draw()});
  draw();
}
