{ /* The opening. One number, p, is how many screens have been scrolled. Every picture, text and the footage is placed from p, so it runs the same forwards and backwards.
     Each full-screen scene always covers the whole window, whatever its size, and a scene is only drawn while some of it can be seen. */
const M=/*MAP*/,root=document.documentElement,sec=$('.open'),stage=$('.show'),fr=$('.fr'),cv=$('.fr canvas'),cx=cv.getContext('2d',{alpha:false}),first=$('.first'),sh=$('.sh'),land=$('.land'),hold=$('.hold'),t1=$('.t1'),li=$$('.lines li'),bar=$('.bar'),pz=id('pause'),big=$('.big'),side2=$$('.fish>h2,.fish>.lead');
const P='img/open/',phone=innerWidth<=600,NIGHT='#001222',BW=1920,BH=1080,NV=M.boat.length,NL=M.hole.length;
/* screens at which things happen */
const K=phone?{T:2.7,out:[.1,.4],pan:[.36,.92],a:[.8,1.32],iris:[.92,1.57],b:[1.4,1.92],pull:[1.62,1.98],c:null,grow:[1.9,2.7]}:{T:4,out:[.2,.5],pan:[.75,1.72],a:[1.64,2.08],iris:[1.68,2.38],b:[2.12,2.68],pull:[2.4,2.9],c:[2.74,3.26],grow:[3.1,4]};
root.style.setProperty('--T',K.T);root.classList.add('mv');
const cl=(x,a=0,b=1)=>x<a?a:x>b?b:x,mix=(a,b,t)=>a+(b-a)*t,on=(p,[a,b])=>cl((p-a)/(b-a)),ss=t=>t*t*(3-2*t);

/* Pictures. All files are fetched early. The ones around the current place are decoded before they're needed, more of them in the direction of the scroll,
   and every tenth one stays decoded, so that a fast scroll always has a close one to show. */
let dirty=true;const step=phone?2:1;
const file=async(u,left=3)=>{try{const r=await fetch(u);if(!r.ok)throw 0;return await r.blob()}catch(e){if(!left)return null;await new Promise(r=>setTimeout(r,400*(4-left)));return file(u,left-1)}};
const seq=(c,n,near)=>{const names=Array.from({length:Math.ceil(n/step)},(_,i)=>P+c+String(i*step).padStart(2,'0')+'.webp'),last=names.length-1,B=[],D=new Map,busy=new Set,stay=i=>i%10===0||i===last;let at=0,dir=1,rest=true;
 const free=j=>j>=0&&j<=last&&B[j]&&!D.has(j)&&!busy.has(j),next=()=>{for(let d=0;d<=near;d++){const a=at+dir*d,b=at-dir*d;if(free(a))return a;if(d<=near/2&&free(b))return b}for(let j=0;j<=last;j++)if(stay(j)&&free(j))return j;return-1};
 const pump=()=>{while(busy.size<4){const j=next();if(j<0)return;busy.add(j);createImageBitmap(B[j]).then(b=>{D.set(j,b);if(Math.abs(j-at)<2)dirty=true}).catch(()=>{B[j]=null}).finally(()=>{busy.delete(j);pump()})}};
 const tidy=w=>{for(const[j,b]of D)if(Math.abs(j-at)>w&&!stay(j)){D.delete(j);setTimeout(()=>b.close(),80)}};
 return{last,async load(){const ord=[...names.keys()].sort((a,b)=>stay(b)-stay(a)||a-b);let k=0;await Promise.all(Array.from({length:6},async()=>{while(k<ord.length){const i=ord[k++];if(B[i]=await file(names[i]))pump()}}))},
  /* the two frames either side of f, and how far it is between them. A frame that isn't ready is replaced by the closest one that is. */
  pair(f){const i=Math.floor(f);if(i!==at||rest){dir=i<at?-1:1;at=i;rest=false;tidy(near+3);pump()}const get=j=>{if(D.has(j))return[D.get(j),j];let g=null;for(const q of D.keys())if(g===null||Math.abs(q-j)<Math.abs(g-j))g=q;return g===null?null:[D.get(g),g]};const A=get(i);return A&&[A,get(Math.min(i+1,last)),f-i]},
  drop(){if(!rest){rest=true;tidy(2)}}}};
const ves=seq(phone?'p':'v',NV,phone?16:12),len=seq(phone?'m':'l',NL,phone?12:8),still={};
const one=async n=>{try{still[n]=await createImageBitmap(await file(P+n+'.webp'));dirty=true}catch(e){}};
const vid=document.createElement('video');Object.assign(vid,{muted:true,loop:true,playsInline:true,preload:'auto'});vid.className='src';vid.setAttribute('aria-hidden','true');stage.prepend(vid);
(async()=>{const a=ves.load();if(!phone)await Promise.all(['side','bridge','bridge_soft','bridge_dark','glass_dark','glass_light'].map(one));const b=len.load();vid.src=P+(phone?'clip_small.mp4':'clip.mp4');await a;await b})();
let stopped=false;pz.onclick=()=>{stopped=!stopped;pz.textContent=stopped?'Play video':'Pause video';stopped?vid.pause():vid.play().catch(()=>{})};

let W,H,dpr,tall,LX;
const size=()=>{W=stage.clientWidth;H=stage.clientHeight;dpr=Math.min(devicePixelRatio||1,2,Math.sqrt(4.8e6/(W*H)));tall=H>W;cv.width=Math.round(W*dpr);cv.height=Math.round(H*dpr);dirty=true};

/* 1. the vessel. Two neighbouring frames are laid over each other with the boat in the same place, so it turns smoothly between them. */
const vessel=p=>{const end=K.pan[0]+(phone?.52:.62),u=cl(p/end),e=ss(u),V=ves.pair(u*ves.last);if(!V)return false;const[A,B,t]=V,bt=i=>M.boat[Math.min(i*step,NV-1)],px=i=>phone?M.px[Math.min(i*step,NV-1)]:0;
 const pw=phone?600:BW,min=Math.max(W/pw,H/BH),z=phone?mix(Math.max(W/pw,.8),Math.max(1,min),e):mix(Math.max(min*1.04,.95),Math.max(min*1.25,1.12),e);
 const i=Math.floor(u*ves.last),j=Math.min(i+1,ves.last),bx=mix(bt(i)[0],bt(j)[0],t),by=mix(bt(i)[1],bt(j)[1],t),x0=mix(px(i),px(j),t);
 const X=cl((phone?.5:tall?.64:mix(.7,.6,e))*W-(bx-x0)*z,W-pw*z,0)-x0*z,Y=cl(phone?.36*H-by*z:tall?.35*H-by*z:mix(cl(444*z+100,.56*H,.7*H),.5*H,e)-by*z,phone?-1e4:H-BH*z,0);
 const put=(F,dx,dy,al)=>{cx.globalAlpha=al;cx.drawImage(F[0],X+(px(F[1])+dx)*z,Y+dy*z,pw*z,BH*z)},a=bt(A[1]),near=A[1]===i;
 put(A,0,0,1);if(!near||Math.abs(bx-a[0])+Math.abs(by-a[1])>.02)put(A,cl(bx-a[0],-60,60),cl(by-a[1],-60,60),1);if(B&&B[1]!==A[1]&&t>.004){const b=bt(B[1]);put(B,cl(bx-b[0],-60,60),cl(by-b[1],-60,60),near?t:1)}cx.globalAlpha=1;return true};

/* 2. the side of the bridge slides across as one camera move, with the lens on its dark far end */
const SW=2491,SH=1785,LC=[934,541];
const lensAt=p=>{const X=(phone||tall?.5:.66)*W,s0=phone?Math.max(.8,H/BH):Math.max(.8,H/BH,(X+60)/LC[0],(W-X+20)/(BW-LC[0])),s=mix(s0,phone?s0:s0*1.1,ss(on(p,[K.iris[0],K.iris[1]+.1]))),Y=(phone||tall?.41:.52)*H;return{s,s0,X,Y:cl(Y-LC[1]*s,H-BH*s,0)+LC[1]*s}};
const pan=p=>{const e=on(p,K.pan),q=e<.5?mix(e,2*e*e,.5):mix(e,1-2*(1-e)*(1-e),.5),s=phone?0:Math.max(W/2058,H/SH)*1.02*mix(.98,1.1,e),L=lensAt(p),fin=L.X-LC[0]*L.s0+40;return{s,R:mix(W+(phone?300:SW*s*.97),phone?Math.min(fin,-40):fin,q),L}};
const sideIn=c=>{const I=still.side,x=c.R-SW*c.s;if(!I||c.R<-10||x>W)return;cx.drawImage(I,x,cl(.5*H-790*c.s,H-SH*c.s,0),SW*c.s,SH*c.s)};

/* 3. the lens. Its blades open onto the footage. */
const lens=(p,c,hole,HX,HY)=>{const L=c.L,settled=on(p,K.pan)>=1,x=settled?L.X-LC[0]*L.s:c.R-40,px=phone?634:0,pw=phone?600:BW,X0=x+px*L.s,Y0=L.Y-LC[1]*L.s;if(X0-(phone?120:520)>W)return;const V=len.pair(on(p,K.iris)*len.last);
 cx.save();if(hole>0){cx.beginPath();cx.rect(0,0,W,H);cx.arc(HX,HY,hole,0,7);cx.clip('evenodd')}
 if(settled||phone||!V){cx.fillStyle=NIGHT;cx.fillRect(settled?0:X0,0,W,H)}if(V){const[A,B,t]=V;cx.drawImage(A[0],X0,Y0,pw*L.s,BH*L.s);if(B&&B[1]!==A[1]&&t>.01){cx.globalAlpha=t;cx.drawImage(B[0],X0,Y0,pw*L.s,BH*L.s);cx.globalAlpha=1}}
 const g=cx.createLinearGradient(X0,0,X0+(phone?160:760*L.s),0);g.addColorStop(0,NIGHT);g.addColorStop(1,'#00122200');cx.fillStyle=g;if(!phone||!settled)cx.fillRect(X0-2,0,W-X0+4,H);
 if(!settled){const fw=phone?120:520,d=cx.createLinearGradient(X0-fw,0,X0+2,0);d.addColorStop(0,'#00122200');d.addColorStop(1,NIGHT);cx.fillStyle=d;cx.fillRect(X0-fw,0,fw+2,H)}cx.restore()};

/* The footage. When the video starts again the browser has no picture for a moment, so the last good one is kept in a canvas and shown until the next is ready.
   The model's box and label are drawn over it, and only once the lens is wide enough to show both whole. */
const mk=(w,h)=>{const c=document.createElement('canvas');if(w){c.width=w;c.height=h}return[c,c.getContext('2d')]},[good,gx]=mk(),[show,wx]=mk(),[mon,mx]=mk(300,176),[grain,nx]=mk(300,176),CW=1280,CH=750,LB=phone?46:27;let have=false,at=0,was='',monWas='';
const grab=t=>{if(vid.readyState<2)return;if(!have){good.width=show.width=vid.videoWidth;good.height=show.height=vid.videoHeight;have=true}gx.drawImage(vid,0,0);at=Math.min(M.box.length-1,Math.floor(t*5+.02));dirty=true;was=monWas=''};
const RV='requestVideoFrameCallback'in vid,next=(n,m)=>{grab(m.mediaTime);vid.requestVideoFrameCallback(next)};if(RV)vid.requestVideoFrameCallback(next);
const AREA=M.box.reduce((a,b)=>[Math.min(a[0],b[2]),Math.min(a[1],b[3]-LB*1.35),Math.max(a[2],b[4]),Math.max(a[3],b[5])],[9e9,9e9,0,0]);
const boxed=al=>{if(!have||was===(was=at+' '+al))return;wx.drawImage(good,0,0);monWas='';if(al<=0)return;const[t,,x,y,r,b]=M.box[at],c='#67c4d1',k=good.width/CW,h=LB*1.35;wx.save();wx.scale(k,k);wx.globalAlpha=al;wx.strokeStyle=wx.fillStyle=c;wx.lineWidth=phone?6:4;wx.strokeRect(x,y,r-x,b-y);wx.font=`600 ${LB}px Hanken,Arial`;wx.fillRect(x-(phone?3:2),y-h,wx.measureText(t).width+LB*.7,h);wx.fillStyle='#001222';wx.fillText(t,x+LB*.3,y-LB*.36);wx.restore()};
/* the same picture as the photo's camera would have seen it on that monitor: softer, darker, less colour, with grain */
{const I=nx.createImageData(300,176),d=I.data;for(let i=0;i<d.length;i+=4){const n=(Math.random()+Math.random()+Math.random()-1.5)*5.5;d[i]=d[i+1]=d[i+2]=n>0?255:0;d[i+3]=Math.abs(n)*2}nx.putImageData(I,0,0)}
const photographed=()=>{if(monWas===was)return;monWas=was;const lay=(op,c,a)=>{mx.globalCompositeOperation=op;mx.globalAlpha=a;mx.fillStyle=c;mx.fillRect(0,0,300,176)};mx.globalCompositeOperation='source-over';mx.globalAlpha=1;mx.imageSmoothingQuality='high';mx.drawImage(show,0,0,300,176);lay('saturation','#808080',.26);lay('multiply','#cfccc4',1);mx.globalCompositeOperation='source-over';mx.globalAlpha=1;mx.drawImage(grain,0,0)};
/* how much of the box to show: none until all of it, and its label, is inside the opening */
const whole=(q,HX,HY,hole)=>{const D=(x,y)=>{const s=x/CW,t=y/CH;return Math.hypot(...[0,1].map(i=>mix(mix(q[0][i],q[1][i],s),mix(q[3][i],q[2][i],s),t)-[HX,HY][i]))},need=Math.max(D(AREA[0],AREA[1]),D(AREA[2],AREA[1]),D(AREA[2],AREA[3]),D(AREA[0],AREA[3]));return ss(cl((hole*.94-need)/(need*.1)))};
/* a picture on any four corners, in thin upright strips, so its top and bottom can bow like the glass */
const film=(I,q,bow=[0,0])=>{const[a,b,c,d]=q,vw=I.width,vh=I.height,flat=Math.abs(a[0]-d[0])+Math.abs(b[0]-c[0])+Math.abs(a[1]-b[1])+Math.abs(d[1]-c[1])+Math.abs(bow[0])<.6;if(flat){cx.drawImage(I,a[0],a[1],b[0]-a[0],d[1]-a[1]);return}
 const n=30,sw=vw/n,top=t=>[mix(a[0],b[0],t),mix(a[1],b[1],t)+bow[0]*4*t*(1-t)],low=t=>[mix(d[0],c[0],t),mix(d[1],c[1],t)+bow[1]*4*t*(1-t)];
 for(let i=0;i<n;i++){const A=top(i/n),B=top((i+1)/n),D=low(i/n),o=Math.min(sw*.2,vw-sw*(i+1));cx.save();cx.transform((B[0]-A[0])/sw,(B[1]-A[1])/sw,(D[0]-A[0])/vh,(D[1]-A[1])/vh,A[0],A[1]);cx.drawImage(I,sw*i,0,sw+o,vh,0,0,sw+o,vh);cx.restore()}};
const rect=(x,y,w,h)=>[[x,y],[x+w,y],[x+w,y+h],[x,y+h]],qm=(a,b,t)=>a.map((k,i)=>[mix(k[0],b[i][0],t),mix(k[1],b[i][1],t)]);

/* 4. the bridge. The glass is cut out of the photo's monitor and the footage is drawn behind it, so the real frame covers its edges. The camera starts close to the glass and pulls back. */
const G=M.glass,GC=[0,1].map(i=>G.quad.reduce((a,k)=>a+k[i],0)/4),GW=(G.quad[1][0]-G.quad[0][0]+G.quad[2][0]-G.quad[3][0])/2,GH=(G.quad[3][1]-G.quad[0][1]+G.quad[2][1]-G.quad[1][1])/2;
const from=(s,C)=>({s,C,X:C[0]-GC[0]*s,Y:C[1]-GC[1]*s});
const restAt=p=>{const min=Math.max(W/BW,H/BH),s=min*mix(1,1.14,ss(on(p,[K.pull[1]-.1,K.grow[1]]))),X=cl((tall?.62:.79)*W-GC[0]*s,W-BW*s,0),Y=cl((tall?.55:.8)*H-GC[1]*s,H-BH*s,0);return from(s,[X+GC[0]*s,Y+GC[1]*s])};
const glassQ=B=>G.quad.map(k=>[B.C[0]+(k[0]-GC[0])*B.s*1.025,B.C[1]+(k[1]-GC[1])*B.s*1.035]),wideQ=B=>{const h=GH*B.s,w=h*CW/CH;return rect(B.C[0]-w/2,B.C[1]-h/2,w,h)};
const photo=(I,B,al)=>{if(!I||al<=0)return;cx.globalAlpha=al;cx.drawImage(I,B.X,B.Y,BW*B.s,BH*B.s);cx.globalAlpha=1},patch=(I,B,al,op)=>{if(!I||al<=0)return;cx.globalAlpha=al;cx.globalCompositeOperation=op;cx.drawImage(I,B.X+G.at[0]*B.s,B.Y+G.at[1]*B.s,I.width*B.s,I.height*B.s);cx.globalCompositeOperation='source-over';cx.globalAlpha=1};

/* 5. the monitor's picture grows into the real Fish 1 section */
let seen=false,vis=false;
const texts=(p,g)=>{const f=(e,a,y)=>{e.style.opacity=a;e.style.transform=a<1?`translateY(${y}px)`:'none';e.style.visibility=a>.01?'visible':'hidden'};
 const o=1-ss(on(p,K.out));f(t1,o,(o-1)*24);const w=[K.a,K.b,K.c];li.forEach((e,i)=>{const k=w[i];if(!k)return f(e,0,0);const a=ss(on(p,[k[0],k[0]+.12])),b=ss(on(p,[k[1]-.1,k[1]]));f(e,a*(1-b),(1-a)*18-b*18)});
 const c=1-ss(cl(g*3));bar.style.opacity=c;bar.style.visibility=c>.01?'visible':'hidden';pz.hidden=p<K.iris[0]+.1;
 sh.style.opacity=Math.max(o,phone?1:ss(on(p,[K.a[0]-.1,K.a[0]+.15])))*(1-ss(cl(g*3)));fr.style.setProperty('--d',1-ss(cl(g*3)))};
/* While it grows, the section is held still on the screen instead of being moved against the scroll, so a late frame can't show it in the wrong place. */
let held=false;const keep=h=>{if(h===held)return;held=h;hold.style.height=h?land.offsetHeight+'px':'';land.classList.toggle('fx',h)};
const landAt=(g,S)=>{ /* g: 0 on the bridge screen, 1 the page itself */
 keep(g>0&&g<1);
 if(g<=0){land.style.clipPath='inset(100% 0 0 0)';land.style.transform='';land.style.pointerEvents='none';return null}
 if(g>=1){land.style.clipPath=land.style.transform=land.style.pointerEvents='';big.style.transform='';side2.forEach(e=>e.style.opacity='');return null}
 land.style.pointerEvents='none';
 if(phone){ /* the page opens downwards from under the footage, then the footage slides away and uncovers the heading. No empty space on the way. */
  const a=ss(on(g,[0,.6])),b=ss(on(g,[.52,1])),y=mix(S.y,61,a),f=y-S.h*b,end=mix(S.y+S.h,H,a),dy=mix(y+S.h+24-big.offsetTop,0,b);
  land.style.transform=`translateY(${dy}px)`;land.style.clipPath=`inset(${Math.max(0,f+S.h-dy)}px 0 calc(100% - ${Math.max(0,end-dy)}px) 0)`;return{x:0,y:f,w:W,h:end-f,fy:f,fmh:S.h,u:ss(g)}}
 const u=ss(g),x=mix(S.x,0,u),w=mix(S.w,W,u),fmh=mix(S.h,Math.min(w*CH/CW,.86*H),cl(u*8)),h=mix(fmh+ss(on(u,[.16,.42]))*.42*H*w/W,H,ss(on(u,[.45,1]))),y=mix(S.y+S.h/2,H/2,Math.pow(u,.6))-h/2,slide=fmh*ss(on(u,[.5,1])),k=w/W,top=y+fmh-slide;
 land.style.transform=`translate(${x}px,${top}px) scale(${k})`;land.style.clipPath=`inset(0 0 calc(100% - ${Math.max(0,(y+h-top)/k)}px) 0)`;
 const sub=ss(on(u,[.76,.97]));side2.forEach(e=>e.style.opacity=sub);const up=big.offsetTop-78;big.style.transform=`translateY(${-up*(1-ss(on(u,[.42,.78])))}px)`;
 return{x,y,w,h,fy:y-slide,fmh,u}};

const paint=(p,g)=>{cx.setTransform(dpr,0,0,dpr,0,0);cx.globalAlpha=1;cx.imageSmoothingQuality=W*H*dpr*dpr>2e6?'medium':'high';
 const c=pan(p),L=c.L,panned=on(p,K.pan);
 if(panned<1){ /* the vessel, until the side of the bridge has covered it */
  if(!vessel(p)&&panned<=0){cv.style.visibility='hidden';landAt(0);return}
  if(panned>0){if(!phone)sideIn(c);lens(p,c,0)}cv.style.visibility='visible';first.style.visibility='hidden';landAt(0);return}
 ves.drop();cv.style.visibility='visible';first.style.visibility='hidden';
 const pull=ss(on(p,K.pull)),irisP=on(p,K.iris),k=irisP*(NL-1),lo=Math.floor(k),hi=Math.ceil(k),r=mix(M.hole[lo],M.hole[hi],k%1)*L.s,far=Math.hypot(W,H),hole=mix(r,far,pull*pull*pull),mv=1-pull,HX=L.X+(mix(M.mid[lo][0],M.mid[hi][0],k%1)-LC[0])*L.s*mv,HY=L.Y+(mix(M.mid[lo][1],M.mid[hi][1],k%1)-LC[1])*L.s*mv;
 cx.fillStyle=NIGHT;cx.fillRect(0,0,W,H);
 if(irisP>0||pull>0){const cs=phone?.625:L.s,f0=rect(L.X-880*cs,L.Y-(phone?375:280)*cs,CW*cs,CH*cs);
  if(phone){const h=W*CH/CW,y=.41*H-h/2,q=qm(f0,rect(0,y,W,h),pull);boxed(whole(q,HX,HY,hole));const N=landAt(g,{x:0,y,w:W,h});
   if(!N){if(have)film(show,q)}else{cx.save();cx.shadowColor='#000a';cx.shadowBlur=60*dpr;cx.fillStyle=NIGHT;cx.fillRect(0,N.y,W,N.h);cx.restore();if(have)film(show,rect(0,N.fy,W,N.fmh))}}
  else{const rest=restAt(p),s0=CH*cs/GH,s=s0*Math.pow(rest.s/s0,pull),C0=[f0[0][0]+CW*cs/2,f0[0][1]+CH*cs/2],m=(s0-s)/(s0-rest.s);let B=from(s,[mix(C0[0],rest.C[0],m),mix(C0[1],rest.C[1],m)]);
   const e=ss(on(pull,[.05,.8]));let q=qm(wideQ(B),glassQ(B),e),bow=G.bow.map(b=>b*B.s*e);const xs=q.map(k=>k[0]),ys=q.map(k=>k[1]),S={x:Math.min(...xs),y:Math.min(...ys)};S.w=Math.max(...xs)-S.x;S.h=Math.max(...ys)-S.y;
   boxed(whole(q,HX,HY,hole));const N=landAt(g,S);let out=0;
   if(N){out=ss(on(N.u,[.01,.2]));const z=rest.s*Math.min(N.w/S.w,3),C=[N.x+N.w/2,N.fy+N.fmh/2],b=from(z,C);b.X=cl(b.X,W-BW*z,0);b.Y=cl(b.Y,H-BH*z,0);B=from(z,[b.X+GC[0]*z,b.Y+GC[1]*z]);q=glassQ(B);bow=G.bow.map(b=>b*z)}
   const quiet=ss(on(pull,[.3,1])),gone=ss(cl(g*2.6));
   if(out<1&&have){film(show,q,bow);if(quiet>0){photographed();cx.globalAlpha=quiet;film(mon,q,bow);cx.globalAlpha=1}patch(still.glass_dark,B,quiet,'source-over')}
   if(pull>0){photo(still.bridge_soft,B,1);photo(still.bridge,B,ss(cl(pull*1.6-.6))*(1-gone));photo(still.bridge_dark,B,.55*(1-pull)+.6*gone);patch(still.glass_light,B,quiet*(1-out),'lighter')}
   if(N&&out>0){const natural=N.w*CH/CW;cx.globalAlpha=out;cx.save();cx.shadowColor='#000a';cx.shadowBlur=60*dpr*out;cx.fillStyle=NIGHT;cx.fillRect(N.x,N.y,N.w,N.h);cx.restore();cx.globalAlpha=out;cx.save();cx.beginPath();cx.rect(N.x,N.y,N.w,N.h);cx.clip();if(have)film(show,rect(N.x,N.fy-(natural-N.fmh)*.3,N.w,natural));cx.restore();cx.globalAlpha=1}}
 }else landAt(0);
 if(pull<1){if(irisP>0){const e=mix(.25,1,cl(pull*4)),Q=cx.createRadialGradient(HX,HY,hole*.62,HX,HY,hole);Q.addColorStop(0,'#00122200');Q.addColorStop(1,`rgba(0,18,34,${mix(.5,.95,e)})`);cx.fillStyle=Q;cx.fillRect(0,0,W,H)}
  lens(p,c,irisP>0?hole:0,HX,HY);
  if(pull>0){const Q=cx.createRadialGradient(HX,HY,hole*.97,HX,HY,hole+mix(20,260,pull)),e=cl(pull*5);Q.addColorStop(0,'#00122200');Q.addColorStop(.12,`rgba(0,18,34,${e})`);Q.addColorStop(1,`rgba(0,18,34,${e*.9})`);cx.fillStyle=Q;cx.fillRect(0,0,W,H)}}
 else len.drop()};

/* The picture follows the scroll and settles about half a second after it. Near the end it catches up, because there the page itself takes over. */
let cur=null,last=0,raw=0;
const draw=()=>{const lock=ss(on(raw,[K.grow[0],K.T-.2])),p=mix(cur,raw,lock),g=on(p,K.grow);if(!dirty&&p===last)return;dirty=false;last=p;texts(p,g);paint(p,raw>=K.T?1:g)};
const tick=(time,dt)=>{const b=sec.getBoundingClientRect(),near=b.bottom>-H*.2;raw=cl(-b.top/H,0,K.T);
 if(cur===null||Math.abs(raw-cur)>2.2)cur=raw;cur+=(raw-cur)*(1-Math.exp(-Math.min(dt,60)/150));if(Math.abs(raw-cur)<.0004)cur=raw;
 const want=near&&cur>K.iris[0]-.3&&raw<K.T&&!stopped&&!document.hidden;if(want!==vis){vis=want;want?vid.play().catch(()=>{}):vid.pause()}
 if(raw>=K.T-.004&&!seen){seen=true;landAt(1);play()}
 if(!near){if(last!==-1){last=-1;landAt(1)}return}
 if(vis&&!RV&&!vid.seeking)grab(vid.currentTime);draw()};
const jump=y=>{if(smooth){smooth.resize();smooth.scrollTo(y,{immediate:true,force:true})}else window.scrollTo({top:y,behavior:'instant'})};
size();cv.style.display='block';blank();landAt(0);
/* a new window size: the same moment of the opening, drawn again at once, so nothing else can show for a frame */
new ResizeObserver(()=>{if(stage.clientWidth===W&&stage.clientHeight===H)return;if((innerWidth<=600)!==phone)return location.reload();const h=H,was=raw;size();if(held)hold.style.height=land.offsetHeight+'px';if(h!==H&&was>0&&was<K.T)jump(sec.offsetTop+was*H);raw=was;if(cur!==null)draw();ScrollTrigger.refresh()}).observe(stage);
gsap.ticker.add(tick);
$$('[data-skip]').forEach(a=>a.addEventListener('click',e=>{e.preventDefault();e.stopPropagation();jump(sec.offsetTop+K.T*H+1);$('#fish h2').focus({preventScroll:true})}));
}
