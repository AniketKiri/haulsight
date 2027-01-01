{
/* Everything is drawn in its finished state first. Motion only runs when GSAP has loaded and the visitor allows it. */
const $=(s,r=document)=>r.querySelector(s),$$=(s,r=document)=>[...r.querySelectorAll(s)],id=i=>document.getElementById(i);
const KNOWN='#67c4d1',NEW='#ff8562',INK='#f6f5f4',PAPER='#001222',EASE='power3.out',calm=matchMedia('(prefers-reduced-motion:reduce)').matches;
let smooth=null;const MOVE=!!(window.gsap&&window.ScrollTrigger)&&!calm;
if(MOVE)gsap.registerPlugin(ScrollTrigger);
const once=(trigger,start,onEnter)=>ScrollTrigger.create({trigger,start,once:true,onEnter});

/* menu and the section you are in */
const mb=id('menu'),nav=id('nav'),links=$$('a',nav),open=o=>{nav.classList.toggle('open',o);mb.setAttribute('aria-expanded',o);mb.textContent=o?'Close':'Menu'};
mb.onclick=()=>open(!nav.classList.contains('open'));nav.onclick=()=>open(false);
addEventListener('keydown',e=>{if(e.key==='Escape'&&nav.classList.contains('open')){open(false);mb.focus()}});addEventListener('click',e=>{if(!e.target.closest('.top'))open(false)});
const where=()=>{let at=null;links.forEach(a=>{if($(a.hash).getBoundingClientRect().top<innerHeight*.45)at=a});links.forEach(a=>{a.classList.toggle('on',a===at);a===at?a.setAttribute('aria-current','true'):a.removeAttribute('aria-current')})};addEventListener('scroll',where,{passive:true});where();

/* Fish 1: A albacore, Y yellowfin, B bigeye, . not seen */
const NAME={A:'Albacore',Y:'Yellowfin',B:'Bigeye'},S=DATA.strips,N=S[0].length,LAST=N-1,bar=j=>`<i class="mark" data-j="${j}" style="left:${j/N*100}%;width:calc(${100/N}% - 1px)"></i>`;
$$('[data-lane]').forEach(e=>{const[f,c]=e.dataset.lane.split(':');e.innerHTML=[...S[f]].map((x,j)=>x===c?bar(j):'').join('')});
$$('[data-strip]').forEach(e=>e.innerHTML=[...S[e.dataset.strip]].map((x,j)=>x==='.'?'':bar(j)).join(''));
const marks=$$('.fish .mark'),now=$('[data-now]'),then=$$('[data-then]').map(e=>({e,f:+e.dataset.then,b:$('b',e),s:$('span',e),end:[$('b',e).textContent,$('span',e).textContent]})),head=$('[data-head]'),seek=id('seek'),tm=id('tm'),pp=id('pp');let shown='';
/* what each fish's row says at moment k. The pipeline's own rule is applied to what it has seen so far (DATA.rule), and the answer is given when the fish was last seen. */
const say=(o,k)=>{const r=DATA.rule[o.f],done=k>=Math.max(...[...S[o.f]].map((x,j)=>x==='.'?-1:j)),x=r[Math.min(Math.max(k,0),LAST)];return done?o.end:x==='.'?['Watching','Too early to say']:x==='P'?['Not sure so far','It’s still watching']:['Steady so far','It’s still watching']};
const draw=k=>{marks.forEach(m=>m.style.opacity=+m.dataset.j<=k?1:0);const done=k>LAST,word=done?'Not sure':k<0?'Watching':NAME[S[0][k]]||shown;
 if(word!==shown){shown=word;now.textContent=word;now.className=done?'end':k<0?'wait':'';if(MOVE&&k>=0)gsap.fromTo(now,{y:8,opacity:.35},{y:0,opacity:1,duration:.15,ease:EASE,overwrite:true})}
 then.forEach(o=>{const[a,b]=say(o,k);if(o.b.textContent!==a){o.b.textContent=a;o.s.textContent=b}o.e.className='c4'+(/^Watch|^Steady/.test(a)?' w':/^Not|^Ask/.test(a)?' p':'')});
 head.style.transform=`translateX(${Math.min(k+1,N)/N*100}%)`;head.style.opacity=done?0:1;seek.value=k+1;tm.textContent=(Math.min(Math.max(k,0),LAST)/5).toFixed(1)+' s';seek.setAttribute('aria-valuetext',tm.textContent+', '+word)};
let run=null;const pos={k:-1},state=()=>{const on=!!run&&run.isActive();pp.textContent=on?'Pause':pos.k>LAST?'Play again':'Play'};
const stop=()=>{if(run)run.kill();run=null;state()},play=()=>{stop();if(pos.k>LAST)pos.k=-1;run=gsap.to(pos,{k:LAST+1,duration:3.6*(LAST+1-pos.k)/(LAST+2),ease:'none',onUpdate:()=>draw(Math.floor(pos.k)),onComplete:()=>{run=null;pos.k=LAST+1;state()}});pp.textContent='Pause'};
seek.max=N+1;id('ctl').hidden=false;pp.hidden=!MOVE;pp.onclick=()=>run?stop():play();seek.oninput=()=>{const k=+seek.value-1;stop();pos.k=k;draw(k);state()};pos.k=LAST+1;draw(LAST+1);state();
/* before it plays: no names and no answers yet */
const blank=()=>{pos.k=-1;draw(-1)};

/* copy the address, for people whose browser has no mail program set up */
{const b=id('copy');if(navigator.clipboard){b.hidden=false;b.setAttribute('aria-live','polite');b.onclick=()=>navigator.clipboard.writeText('aniketkiri.ai@gmail.com').then(()=>{b.textContent='Copied';setTimeout(()=>b.textContent='Copy address',2000)},()=>b.hidden=true)}}

/* Rolling digits. The real number sits in the page as plain text; the rolling copy is only for the eye. */
const roll=(e,text)=>{text=String(text);if(!MOVE)return void(e.textContent=text);if(e.said===text)return;let o=$('.od',e);if(!o){e.innerHTML='<span class="vh"></span><span class="od" aria-hidden="true"></span>';o=$('.od',e)}
 e.said=text;e.firstChild.textContent=text;const c=[...text],old=[...o.children],n=old.length-c.length;
 const cells=c.map((x,i)=>{const was=old[i+n],d=/\d/.test(x);if(was&&was.d===d&&(d||was.textContent===x))return was;const s=document.createElement('span');s.d=d;s.className=d?'dg':'';s.innerHTML=d?'<em>0<br>1<br>2<br>3<br>4<br>5<br>6<br>7<br>8<br>9</em>':'';if(!d)s.textContent=x;return s});
 if(cells.some((s,i)=>s!==old[i])||n)o.replaceChildren(...cells);o.offsetWidth;cells.forEach((s,i)=>{if(s.d){s.style.setProperty('--w',(cells.length-1-i)*40+'ms');s.firstChild.style.transform=`translateY(${-c[i]*10}%)`}})};

/* calculator */
const INP=[['v','Boats',1,50,1,5,x=>x],['e','Hauls per boat, per day',1,12,1,3,x=>x],['m','Minutes of video per haul',5,480,5,30,x=>x],['p','Data price per MB',.02,2,.02,.2,x=>'£'+x.toFixed(2)],['s','Hauls a person checks',0,100,5,20,x=>x+'%']],MORE=[['t','Minutes for each check',1,30,1,5,x=>x],['r','Reviewer cost per hour',10,60,1,22,x=>'£'+x]],ALL=INP.concat(MORE);
let keep={};try{keep=JSON.parse(localStorage.haulsight2||'{}')||{}}catch(e){}
const field=i=>`<div class="f"><label for="${i[0]}">${i[1]}<output id="o_${i[0]}" for="${i[0]}"></output></label><input type="range" id="${i[0]}" min="${i[2]}" max="${i[3]}" step="${i[4]}" value="${Number.isFinite(keep[i[0]])?keep[i[0]]:i[5]}"></div>`;
id('inputs').innerHTML=INP.map(field).join('');id('inputs2').innerHTML=MORE.map(field).join('');if(keep.g>0)id('g').value=keep.g;
const gb=x=>'£'+x.toLocaleString('en-GB',{maximumFractionDigits:x<100?2:0,minimumFractionDigits:x<100?2:0}),mb2=x=>x.toLocaleString('en-GB',{maximumFractionDigits:1})+' MB',vol=x=>x>=1000?(x/1000).toLocaleString('en-GB',{maximumFractionDigits:x<1e5?1:0})+' GB':mb2(x),cost={a:0,b:0,w:1};let said;
const paint=()=>{id('ba').style.transform=`scaleX(${cost.a?1:0})`;id('bb').style.transform=`scaleX(${cost.w})`};
const calc=first=>{const q={};ALL.forEach(i=>{q[i[0]]=+id(i[0]).value;id('o_'+i[0]).textContent=i[6](q[i[0]])});q.g=Math.max(0,+id('g').value||0);if(first!==true)try{localStorage.haulsight2=JSON.stringify(q)}catch(e){}
 const n=q.v*q.e,s=q.s/100,a=n*q.m*q.g,b=a*s,h=n*s*q.t/60,A=a*q.p,B=b*q.p,to={a:a*30,b:b*30,w:a?b/a:0},at=` at £${q.p.toFixed(2)} per MB`;roll(id('oa'),vol(to.a));roll(id('ob'),vol(to.b));id('pa').textContent=gb(A*30)+at;id('pb').textContent=gb(B*30)+at;id('less').textContent=b<a?`At that example price: ${gb((A-B)*30)} less in 30 days.`:'';
 if(MOVE&&first!==true)gsap.to(cost,{...to,duration:.4,ease:EASE,overwrite:true,onUpdate:paint});else{Object.assign(cost,to);paint()}
 clearTimeout(said);said=setTimeout(()=>id('diff').textContent=b<a?`${100-q.s}% less video to send`:a?'No difference when a person checks every video':'Type in the MB per minute to see a result',first===true?0:250);
 id('work-t').innerHTML='<thead><tr><th>Per day</th><th>Every video</th><th>Only checked hauls</th></tr></thead><tbody>'+[['Data sent',mb2(a),mb2(b)],['Data cost',gb(A),gb(B)],['Data cost, 30 days',gb(A*30),gb(B*30)],['Checking time',h.toFixed(2)+' h',h.toFixed(2)+' h'],['Checking cost',gb(h*q.r),gb(h*q.r)]].map(r=>`<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2]}</td></tr>`).join('')+'</tbody>'};
id('calculator').oninput=calc;calc(true);

/* 100 fish: the same marks change group when the camera type changes */
const H=id('hundred'),fields=$$('.field',H);H.insertAdjacentHTML('beforeend','<i class="fm" aria-hidden="true"></i>'.repeat(100));const fm=$$('.fm',H);let cam=0;
const [K,W]=DATA.hundred,groups=[[],[]];
for(let i=0;i<100;i++)groups[0].push(i<K[0]?0:i<K[0]+K[1]?1:2);
{const g=[...groups[0]];let give=K[0]-W[0],toWrong=W[1]-K[1];for(let i=K[0]-give;i<K[0];i++)g[i]=toWrong-->0?1:2;groups[1]=g}
/* Only the marks that change group move, and they shrink away before they grow again in their new place, so no two marks ever overlap. */
const place=quick=>{const one=innerWidth<=560,cols=one?16:8,box=H.getBoundingClientRect(),wF=fields[0].clientWidth,gap=one?5:7,s=Math.min(30,(Math.min(wF,420)-gap*(cols-1))/cols);
 const tall=fields.map((f,i)=>Math.ceil(Math.max(K[i],W[i])/cols)),high=Math.max(...tall);fields.forEach((f,i)=>f.style.height=(one?tall[i]:high)*(s+gap)-gap+'px');const o=fields.map(f=>{const r=f.getBoundingClientRect();return[r.left-box.left,r.top-box.top]}),n=[0,0,0],was=groups[0],g=groups[cam];
 const order=[...g.keys()].sort((a,b)=>g[a]-g[b]||(was[a]!==g[a])-(was[b]!==g[b])||a-b);
 order.forEach(i=>{const m=fm[i],k=g[i],j=n[k]++,x=o[k][0]+j%cols*(s+gap),rw=Math.floor(j/cols),y=o[k][1]+(one?rw:high-1-rw)*(s+gap),set=()=>{m.className='fm'+['',' w',' m'][k];m.at=k;if(MOVE)gsap.set(m,{x,y});else m.style.transform=`translate(${x}px,${y}px)`};
  m.style.width=m.style.height=s+'px';m.style.setProperty('--c',cam?NEW:KNOWN);if(MOVE)gsap.killTweensOf(m);
  if(MOVE&&!quick&&m.at!==k)gsap.to(m,{scale:0,duration:.25,ease:'power2.in',onComplete:()=>{set();gsap.to(m,{scale:1,duration:.35,delay:.05+j*.004,ease:EASE})}});else{set();if(MOVE)quick?gsap.set(m,{scale:1}):gsap.to(m,{scale:1,duration:.2})}})};
/* the three totals roll to their new value */
const pick=c=>{cam=c;const T=DATA.hundred[c];T.forEach((x,i)=>roll(id('n'+i),x));[0,1].forEach(i=>id('k'+i).setAttribute('aria-pressed',i===c))};
[0,1].forEach(i=>id('k'+i).onclick=()=>{pick(i);place();const T=DATA.hundred[i];swap(i);id('said').textContent=`${i?'New cameras':'Cameras it knows'}: ${T[0]} named correctly, ${T[1]} given the wrong name, ${T[2]} missed.`});pick(0);place(true);document.fonts.ready.then(()=>place(true));

/* Real pictures. The switch above shows its own three; on a small screen they are swiped one at a time. */
/* a scan line passes over each picture, then the model's boxes settle on it. The boxes are there the whole time. */
const scan=s=>{if(!MOVE)return;$$('.pic1',s).forEach((p,i)=>{let l=$('.sweep',p);if(!l){l=document.createElement('i');l.className='sweep';p.append(l)}
 gsap.killTweensOf(l);gsap.fromTo(l,{xPercent:-100,x:0},{x:()=>p.clientWidth*1.3,duration:1.1,delay:i*.18,ease:'power2.inOut'});gsap.fromTo($$('.bx',p),{scale:1.35},{scale:1,duration:.6,delay:.5+i*.18,ease:EASE,overwrite:true})})};
const swap=i=>['known','new'].forEach((g,j)=>{const s=id('ph-'+g);if(i===j&&s.hidden)s.classList.add('sw');s.hidden=i!==j;s.nav();if(i===j){s.scrollLeft=0;s.nav();scan(s)}});
/* The extra pictures slide. Smooothy moves them; without it, or with reduced motion, they are a plain grid or a list to swipe. */
const more=id('ph-more'),GLIDE=MOVE&&!!window.Smooothy;more.nav=()=>{};
if(GLIDE){more.classList.add('glide');id('hint').hidden=false;const all=$$('.ph',more),n=all.length;let x0=0,i0=0,far=false;$$('img',more).forEach(i=>i.draggable=false);
 const lit=i=>{all.forEach((e,j)=>e.classList.toggle('at',i===j));if(num)num.textContent=`${i+1} of ${n}`};let num=null;
 const s=new window.Smooothy(more,{infinite:true,snap:true,lerpFactor:.16,onResize:c=>c.config.dragSensitivity=1/(c.viewport.itemWidth||600),onSlideChange:i=>lit(i)});
 const bar=document.createElement('div');bar.className='gn';bar.innerHTML='<button type="button" class="btn alt">Previous</button><span aria-live="polite"></span><button type="button" class="btn alt">Next</button>';more.after(bar);num=bar.children[1];bar.firstChild.onclick=()=>s.goToPrev();bar.lastChild.onclick=()=>s.goToNext();lit(0);
 /* the end of a drag is not a click, and the keyboard brings its picture into view */
 more.addEventListener('pointerdown',e=>{x0=e.clientX;i0=Math.round(-s.target);far=false});addEventListener('pointermove',e=>{if(s.isDragging&&Math.abs(e.clientX-x0)>6)far=true});more.addEventListener('click',e=>{if(far&&e.detail){e.stopPropagation();e.preventDefault()}far=false},true);
 more.addEventListener('focusin',e=>{if(!e.target.matches(':focus-visible'))return;const i=all.indexOf(e.target.closest('.ph')),at=Math.round(-s.target);let d=((i-at)%n+n)%n;if(d>n/2)d-=n;s.target=-(at+d)});
 /* a short pull is enough to move on by one */
 const end=x=>{const d=x-x0;if(far&&Math.abs(d)>50&&Math.round(-s.target)===i0)s.target=-(i0-Math.sign(d))};addEventListener('mouseup',e=>end(e.clientX));addEventListener('touchend',e=>end(e.changedTouches[0].clientX));
 gsap.ticker.add(()=>s.update())}
$$('.strip').filter(s=>!GLIDE||s!==more).forEach(s=>{const all=$$('.ph',s),bar=document.createElement('div');bar.className='pn';bar.innerHTML='<button type="button" class="btn alt">Previous</button><span aria-live="polite"></span><button type="button" class="btn alt">Next</button>';s.after(bar);
 const [a,n,b]=bar.children,at=()=>Math.round(s.scrollLeft/(all[1].offsetLeft-all[0].offsetLeft||1)),go=d=>s.scrollTo({left:(at()+d)*(all[1].offsetLeft-all[0].offsetLeft),behavior:calm?'auto':'smooth'});
 s.nav=()=>{bar.hidden=s.hidden;const i=at();n.textContent=`${i+1} of ${all.length}`;a.disabled=i<1;b.disabled=i>all.length-2};a.onclick=()=>go(-1);b.onclick=()=>go(1);s.addEventListener('scroll',s.nav,{passive:true});s.nav()});
/* buttons fill from where the pointer came in, and report links from the side it came in */
if(matchMedia('(hover:hover)').matches){const from=(e,v)=>{const r=e.getBoundingClientRect();e.style.setProperty('--bx',v.clientX-r.left+'px');e.style.setProperty('--by',v.clientY-r.top+'px');e.style.setProperty('--o',v.clientY<r.top+r.height/2?'0%':'100%')};$$('.btn,.links a').forEach(e=>['pointerenter','pointerleave'].forEach(k=>e.addEventListener(k,v=>from(e,v))))}
const lb=id('lb');$$('.pic1').forEach(p=>p.onclick=()=>{const c=p.parentNode.cloneNode(true),d=document.createElement('div');d.className='pic1';d.append(...c.firstChild.childNodes);$$('.sweep',d).forEach(e=>e.remove());$$('.bx',d).forEach(e=>e.style.transform='');c.firstChild.replaceWith(d);c.querySelector('figcaption b').id='lbt';d.firstChild.loading='eager';lb.firstChild.replaceChildren(c);if(smooth)smooth.stop();lb.showModal()});
lb.lastChild.onclick=()=>lb.close();lb.onclick=e=>{if(e.target===lb)lb.close()};lb.onclose=()=>{if(smooth)smooth.start()};

/* ranges and lines */
const key=`<div class="key"><span><i style="background:${KNOWN}"></i>Known cameras</span><span><i style="background:${NEW}"></i>New cameras</span></div>`;
const rows=(e,list,max,f)=>id(e).innerHTML=key+`<div class="r ax"><span></span><div class="t">${[0,.5,1].map(t=>`<span style="left:${t*100}%">${t*max}</span>`).join('')}</div><span></span></div>`+list.map(r=>`<div class="r"><b>${r.n}</b><div class="t">${[r.a,r.b].map((d,i)=>d?`<s style="top:${i?27:11}px;left:${d[1]/max*100}%;width:${(d[2]-d[1])/max*100}%;background:${i?NEW:KNOWN}"></s><em style="top:${i?28:12}px;left:${d[0]/max*100}%;background:${i?NEW:KNOWN}"></em>`:'').join('')}</div><span class="v">${f(r.a[0])} and ${r.b?f(r.b[0]):'not scored'}${r.t?`<b>${r.t}</b>`:''}</span></div>`).join('');
rows('errs',DATA.errors,60,x=>x.toFixed(1));rows('spec',DATA.species,1,x=>x.toFixed(3));
id('c1').insertAdjacentHTML('beforebegin',`<div class="rc1">${key.replace('</div>','<span><i class="rnd"></i>At random</span></div>')}</div>`);$('.rc1').append(id('c1'));
const off={c1:0,c2:0,k:0},frame=(W,H,L,xl)=>[0,.25,.5,.75,1].map(t=>{const y=10+(H-60)*(1-t);return`<path d="M${L} ${y}H${W-8}" stroke="${t?'#2f3e4d':INK}"/><text x="${L-8}" y="${y+5}" text-anchor="end">${t*100}%</text>`}).join('')+`<text x="${(L+W)/2}" y="${H-4}" text-anchor="middle">${xl}</text>`;
const line=(d,q,w,o)=>`<path d="M${d}" pathLength="1" stroke-dasharray="1" stroke-dashoffset="${o}" fill="none" stroke="${q}" stroke-width="${w}"/>`;
const chart=(name,xl,body)=>{const s=id(name),W=s.clientWidth,H=s.clientHeight,L=48;if(!W)return;s.setAttribute('viewBox',`0 0 ${W} ${H}`);s.innerHTML=`<g font-family="Hanken,Arial" font-size="15" fill="${INK}">${frame(W,H,L,xl)}${body(t=>L+(W-L-8)*t,t=>10+(H-60)*(1-t),W,H)}</g>`};
const c1=()=>{const k=+id('rs').value,m=Math.max(0,k+off.k);chart('c1','Share of results checked',(X,Y,W,H)=>[0,10,20,30,40,50].map(t=>`<text x="${Math.min(X(t/50),W-18)}" y="${H-28}" text-anchor="middle">${t}%</text>`).join('')+`<path d="M${X(0)} ${Y(0)}L${X(1)} ${Y(.5)}" stroke="${INK}" stroke-dasharray="5 5"/><path d="M${X(m/50)} 10V${H-50}" stroke="${INK}"/>`+DATA.curve.map((c,i)=>line(c.slice(0,51).map((t,j)=>X(j/50)+' '+Y(t)).join('L'),[KNOWN,NEW][i],3,off.c1)+`<circle cx="${X(m/50)}" cy="${Y(c[Math.floor(m)]+(c[Math.ceil(m)]-c[Math.floor(m)])*(m%1))}" r="7" fill="${[KNOWN,NEW][i]}" stroke="${PAPER}" stroke-width="2"/>`).join(''));
 id('ro').textContent=id('rr').textContent=k+'%';[0,1].forEach(i=>id('r'+i).textContent=(DATA.curve[i][k]*100).toFixed(1)+'%')};
const c2=()=>chart('c2','How sure the model says it is',(X,Y,W,H)=>[0,.5,1].map(t=>`<text x="${Math.min(X(t),W-20)}" y="${H-28}" text-anchor="middle">${t*100}%</text>`).join('')+`<path d="M${X(0)} ${Y(0)}L${X(1)} ${Y(1)}" stroke="${INK}" stroke-dasharray="5 5"/>`+DATA.reliability.map((c,i)=>line(c.map(p=>X(p[0])+' '+Y(p[1])).join('L'),[KNOWN,NEW][i],3,off.c2)+c.map(p=>`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="4.5" fill="${[KNOWN,NEW][i]}"/>`).join('')).join('')+`<text x="${X(.03)}" y="${Y(.93)}" font-weight="600" fill="${KNOWN}">Known cameras</text><text x="${X(.03)}" y="${Y(.93)+20}" font-weight="600" fill="${NEW}">New cameras</text>`);
id('rs').oninput=c1;const see=new ResizeObserver(()=>{c1();c2()});see.observe(id('c1'));see.observe(id('c2'));let rw=innerWidth;addEventListener('resize',()=>{if(innerWidth!==rw){rw=innerWidth;place(true)}});
const top=Math.max(...$$('#sp u').map(u=>+u.dataset.ms));$$('#sp u').forEach(u=>u.style.width=u.dataset.ms/top*100+'%');

if(MOVE){
 /* gentle wheel scrolling. Touch, keys and the scrollbar stay the browser's own. */
 smooth=window.Lenis?new Lenis({lerp:.11,wheelMultiplier:1,smoothWheel:true,syncTouch:false}):null;
 if(smooth){smooth.on('scroll',ScrollTrigger.update);gsap.ticker.add(t=>smooth.raf(t*1000));gsap.ticker.lagSmoothing(0);
 }
 /* links inside the page land with the heading just under the menu. Far away it goes straight there, so nothing has to fly past first. */
 const goTo=(to,far)=>{const y=Math.max(0,Math.round(to.id==='main'?0:to.getBoundingClientRect().top+scrollY-parseFloat(getComputedStyle(to).scrollMarginTop))),now=far||Math.abs(y-scrollY)>2*innerHeight;if(smooth)smooth.resize(),smooth.scrollTo(y,now?{immediate:true,force:true}:{duration:.8});else window.scrollTo({top:y,behavior:now?'instant':'smooth'})};
 document.addEventListener('click',e=>{const a=e.target.closest('a[href^="#"]');if(!a||a.matches('[data-skip]')||e.ctrlKey||e.metaKey||e.shiftKey)return;const to=$(a.hash);if(!to)return;e.preventDefault();history.pushState(null,'',a.hash);goTo(to);if(!to.hasAttribute('tabindex'))to.setAttribute('tabindex','-1');to.focus({preventScroll:true})});
 addEventListener('load',()=>{const to=location.hash.length>1&&id(location.hash.slice(1));if(to&&to.id!=='fish')requestAnimationFrame(()=>goTo(to,true))});
 /* 1. the opening */
 /*OPENING*/
 /* From here on everything is readable before anything moves. Motion only points at things that are already there. */
 /* 2. the four steps, each with the part of the picture it is about. On a screen with room for it the picture stays put and scrolling moves the steps; otherwise they play once. */
 {const li=$$('.steps li'),scene=$('.scene'),track=$('.track'),how=$('.how'),t=gsap.timeline({paused:true,defaults:{ease:'none',duration:.9},onUpdate:()=>{const at=Math.min(3,Math.floor(t.time()));li.forEach((e,i)=>e.classList.toggle('on',t.time()>0&&i===at))}});li.forEach((e,i)=>t.fromTo(e,{'--p':0},{'--p':1},i));
  t.fromTo('.scan',{x:0,opacity:1},{x:()=>$('.tape').clientWidth},0).to('.scan',{opacity:0,duration:.2},.8).fromTo('.spot',{scale:1.6},{scale:1,ease:EASE,duration:.7},1).fromTo('.rec>div:not(.rh):not(.chk)',{'--p':0},{'--p':1},2).fromTo('.chk',{'--p':0},{'--p':1},3);
  const fits=innerWidth>820&&scene.offsetHeight<=innerHeight-80;
  if(fits){how.classList.add('pinned');const run=()=>innerHeight*1.6,fit=()=>track.style.height=scene.offsetHeight+run()+'px';fit();ScrollTrigger.addEventListener('refreshInit',fit);ScrollTrigger.create({trigger:track,start:'top 76px',end:()=>'+='+run()*.92,scrub:.4,animation:t})}
  else once('.steps','top 70%',()=>t.play())}
 /* headings light up word by word as they come up the screen. They can be read the whole time. */
 $$('main h2').filter(h=>!h.closest('.fish')).forEach(h=>{h.innerHTML=h.textContent.split(' ').map(w=>`<span>${w}</span>`).join(' ');gsap.fromTo(h.children,{color:'#6c7782'},{color:INK,stagger:.12,ease:'none',scrollTrigger:{trigger:h,start:'top 88%',end:'top 55%',scrub:.3}})});
 /* the line under the menu shows how far down the page you are */
 ScrollTrigger.create({start:0,end:'max',onUpdate:s=>$('.top').style.setProperty('--read',s.progress.toFixed(4))});
 /* the edge of a panel lights up near the pointer */
 if(matchMedia('(hover:hover)').matches)$$('.edge').forEach(e=>{e.addEventListener('pointermove',v=>{const r=e.getBoundingClientRect();e.style.setProperty('--x',v.clientX-r.left+'px');e.style.setProperty('--y',v.clientY-r.top+'px');e.classList.add('lit')});e.addEventListener('pointerleave',()=>e.classList.remove('lit'))});
 /* the three totals and the pictures, the first time they are seen */
 once('#hundred','top 75%',()=>$$('#hundred .dg em').forEach(i=>{const to=i.style.transform;i.style.transition='none';i.style.transform='none';i.offsetWidth;i.style.transition='';i.style.transform=to}));
 $$('.strip').forEach(s=>once(s,'top 75%',()=>scan(s)));
 /* 4. a square the size of the video shrinks to the size of the record */
 const kk=Math.sqrt(DATA.rec/1000/DATA.clip);once('.box','top 60%',()=>gsap.timeline().set('#ghost',{opacity:1}).fromTo('#ghost',{scale:1},{scale:kk,duration:1,ease:'power3.inOut'}).to('#ghost',{opacity:0,duration:.2}));
 /* 6. the lines of the two columns draw in together, once */
 once('.std .col','top 75%',()=>gsap.fromTo('.std .col li,.std .col h3',{'--p':0},{'--p':1,duration:.9,ease:EASE}));
 /* 7. the bars fill at a tenth of the measured speed over their finished shape, and the marker slides along the lines */
 once('#sp','top 78%',()=>$$('#sp u').forEach(u=>gsap.fromTo(u,{'--f':0},{'--f':1,duration:u.dataset.ms/100,ease:'none'})));
 once('#c1','top 75%',()=>gsap.fromTo(off,{k:-9},{k:0,duration:.9,ease:EASE,onUpdate:c1}));
 /* 8. the number is tied to its file */
 once('.trace','top 80%',()=>gsap.fromTo('.wire u',{scaleX:0},{scaleX:1,duration:.8,ease:EASE}));
 $$('details').forEach(d=>d.addEventListener('toggle',()=>setTimeout(()=>ScrollTrigger.refresh(),420)));addEventListener('load',()=>ScrollTrigger.refresh());
}
}
