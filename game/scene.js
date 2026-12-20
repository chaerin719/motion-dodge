// 가상 해상도 1000×600. 원근에 따라 차선 간격과 물체 크기가 함께 변한다.
const screenCanvas=document.getElementById('track'),view=screenCanvas.getContext('2d');
const back=document.createElement('canvas');
back.width=screenCanvas.width; back.height=screenCanvas.height;
let g=back.getContext('2d');
g.scale(1.6,1.6);
function grad(y,h,...colors){
  const f=g.createLinearGradient(0,y,0,y+h);
  colors.forEach((c,i)=>f.addColorStop(i/(colors.length-1),c));return f;
}
function box(x,y,w,h,c,r=0){
  g.fillStyle=c;
  if(!r)g.fillRect(x,y,w,h);
  else{g.beginPath();g.roundRect(x,y,w,h,r);g.fill()}
}
function oval(x,y,w,h,c){
  g.fillStyle=c;g.beginPath();g.ellipse(x,y,w,h,0,0,Math.PI*2);g.fill();
}
function path(color,...pts){
  g.fillStyle=color;g.beginPath();g.moveTo(pts[0],pts[1]);
  for(let i=2;i<pts.length;i+=2)g.lineTo(pts[i],pts[i+1]);g.closePath();g.fill();
}
function line(color,width,...pts){
  g.beginPath();g.strokeStyle=color;g.lineWidth=width;g.moveTo(pts[0],pts[1]);
  for(let i=2;i<pts.length;i+=2)g.lineTo(pts[i],pts[i+1]);g.stroke()
}
function glow(color,size){g.shadowBlur=size;g.shadowColor=color}
let seed=147;
function random(){seed=(seed*16807)%2147483647;return seed/2147483647}
function skyline(){
  box(0,0,1000,260,grad(0,250,'#161440','#453998','#b263c1','#ff838f','#ffcf89'));
  const halo=g.createRadialGradient(500,188,16,500,188,360);
  halo.addColorStop(0,'#ffb84eaa');halo.addColorStop(.5,'#ff6f7a40');halo.addColorStop(1,'#ff727000');
  box(0,0,1000,253,halo);
  for(let i=0;i<145;i++){
    let x=random()*1000,y=random()*154;
    oval(x,y,random()+.2,1,'#f8f6ff9c');
    if(i%14===0){box(x-3,y-.4,6,.8,'#fff');box(x-.4,y-4,.8,8,'#fff')}
  }
  for(const [x,y] of [[680,65],[322,87],[150,122]]){
    path('#ffedee90',x,y,x+64,y-25,x+8,y-2);oval(x,y,1.5,1.5,'white');
  }
  for(let j=0;j<24;j++){
    let x=random()*1000,y=75+random()*120,w=25+random()*90;
    path('#ffbdde24',x-w,y+9,x-22,y,x+25,y,x+44,y+5,x+w,y+9);
    box(x-w,y+9,2*w,.8,'#ffcecb66')
  }
  g.save();g.beginPath();g.arc(500,181,88,0,Math.PI*2);g.clip();
  const sun=grad(93,175,'#fffacb','#ffc66d','#ff7160');
  box(412,92,176,63,sun);
  for(let i=0;i<8;i++)box(412,156+13*i,176,12-i,sun);
  g.restore();
  // 산과 도심의 불빛
  for(let j=0;j<2;j++){
    let y=220;
    for(let i=0;i<1000;i+=30){
      const ny=216+j*10-Math.abs(i-500)*.09-random()*31;
      path(j?'#8654a5':'#b965ac',i,y,i+30,ny,i+30,260,i,260);y=ny
    }
  }
  for(let k=0;k<3;k++){
    let x=-10;
    while(x<1000){
      const w=12+random()*(16+k*20),d=Math.abs(x+w/2-500)/500;
      const h=(24+random()*(40+145*d))*(.46+.33*k)*(.34+.8*d);
      const y=254-h,c=['#744699','#432f82','#1e1b52'][k],edge=['#b364a8','#8353ae','#453884'][k];
      box(x,y,w,h,c);box(x+(x>500?0:w*.72),y,w*.28,h,edge);
      if(h>65){
        box(x+5,y-7,w-12,7,c);
        box(x+10,y-14-random()*24,2,40,c);
        oval(x+w-5,y-2,1.7,1.7,'#ff7788');
        box(x+(x>500?0:w-2),y,2,h,random()>.5?'#eb79c6':'#6eb4ff');
      }
      for(let r=y+7;r<248;r+=6)for(let s=x+3;s<x+w-6;s+=7){
        if(random()>.64)box(s,r,3.7,2,random()>.5?'#ffbd9baa':'#a6c4ff77')
      }
      x+=w+random()*4;
    }
  }
  // 좌우 타워와 연결 케이블
  for(const mirror of [1,-1]){
    g.save();if(mirror<0){g.translate(1000,0);g.scale(-1,1)}
    for(const [x,y,s] of [[349,166,.4],[238,84,.78],[58,25,1.12]]){
      g.save();g.translate(x,y);g.scale(s,s);
      for(let i=0;i<9;i++)line('#33205eaa',2,0,12+i*13,180-i*12,(253-y)/s);
      path('#16183f',-32,350,-9,0,6,0,10,350);
      path('#6d4ac2',6,0,13,12,23,350,10,350);
      box(2,5,3,320,'#bda6ff');
      for(let i=0;i<3;i++)box(-9,14+7*i,7,3,'#fd7da3');
      glow('#ff5189',12);oval(-2,-3,3,3,'#ffc8da');glow('',0);g.restore()
    }
    g.restore()
  }
  box(0,250,1000,350,grad(250,350,'#733d82','#312860','#201d4c','#141331'));
  // 수면 위에 반사된 도시 불빛
  for(let i=0;i<1350;i++){
    const x=random()*1000,y=251+random()*170;
    if(Math.abs(x-500)<(y-236)*2.15)continue;
    box(x,y,random()*22+3,random()*2+.3,['#fbc6c54a','#b092ff33','#ff7abe3a','#17184277'][i%4]);
  }
  for(const sign of [-1,1]){
    g.save();g.translate(500,238);g.scale(sign,1);
    path('#111031',0,0,615,280,615,362,578,362);
    path('#503c89',0,0,573,362,510,362);
    path('#2c275c',0,0,498,362,462,362);
    path('#8e81ef44',0,0,193,362,175,362);
    path('#ffe4f530',0,0,184,362,178,362);
    path('#97a2ff',0,0,549,362,543,362);
    path('#19163d',0,0,640,234,640,400);
    path('#5046a2',0,0,640,246,640,303);
    path('#ffc7f1',0,0,640,242,640,249);
    glow('#ba54ff',13);path('#b878ff',0,0,640,300,640,311);glow('',0);
    path('#634ca2',0,0,640,361,640,390);
    g.restore()
  }
  glow('#fa7fa3',14);box(464,246,72,4,'#ffcccc');glow('',0)
}
skyline();g=view;g.scale(1.6,1.6);
function road(t){
  g.drawImage(back,0,0,1000,600);
  for(let i=0;i<15;i++){
    const z=((i+t*2.5)%15)/15, d=14+425*z**3, a=d/257, y=238+d;
    line('#a897fb30',1.3*a,500-1.46*d,y,500+1.46*d,y);
    for(let sign of [-1,1]){
      const x=500+.49*d*sign;
      path('#d7d5ff',x-4*a,y,x+4*a,y,x+4*a+23*sign*a*z,y+46*a*z,x-4*a+23*sign*a*z,y+46*a*z);
      g.save();g.translate(500,238);g.scale(sign*a,a);
      path('#0e1230',387,153,407,161,407,250,387,239);
      path('#908bff',391,156,403,161,403,181,391,176);
      if(i%2===0){
        line('#141337',9,409,182,409,-119,351,-148,323,-148);
        line('#b39aff',2,404,166,404,-116,349,-143,323,-143);
        glow('#82caff',16*a);box(310,-151,44,8,'#ddffff',4);glow('',0)
      }
      for(let j=0;j<3;j++){
        const dx=290+26*j;
        path('#83ffef',dx,171+j*16,dx-12,166+j*16,dx+1,189+j*16,dx-6,200+j*16,dx+5,207+j*16,dx+13,192+j*16)
      }
      g.restore()
    }
  }
}

// 주황색 차단벽. 낮은 벽 둘은 한 차선만 비워 두고, 가로 막대는 아래가 열려 있다.
function panel(w,h){
  box(-w/2-4,-h-5,w+8,h+10,'#1c153e',13);
  box(-w/2,-h,w,h,grad(-h,h,'#ffe299','#ff6438','#ce2757'),10);
  box(-w/2+7,-h+8,w-14,h-16,'#421f43',7);
  g.save();g.beginPath();g.rect(-w/2+10,-h+11,w-20,h-22);g.clip();
  for(let j=-w/2-30;j<w/2;j+=42)path('#ff8647',j,0,j+25,0,j+59,-h,j+34,-h);
  g.restore();
  for(const side of [-1,1]){
    const x=side*(w*.5-18);
    glow('#ff3328',15);oval(x,-h+7,5,5,'#ffffc0');glow('',0)
  }
}
function obstacle(target,depth,t){
  const d=depth*257;
  g.save();g.translate(500,238+d);g.scale(depth,depth);
  if(target==='duck'){
    oval(0,0,370,14,'#0d0e2a77');
    for(let x of [-355,355]){
      box(x-11,-145,22,145,'#321939');box(x-8,-145,6,145,'#ff7054')
    }
    g.translate(0,-95);panel(742,67);
    for(let x of [-245,0,245]){
      box(x-45,-63,90,60,'#6c2343',11);line('#fff3d1',13,x-26,-46,x,-22,x+26,-46)
    }
  }else{
    for(let lane of [-1,0,1]){
      g.save();g.translate(lane*251,0);
      if(lane===(target==='left'?-1:1)){
        glow('#44ff99',19);
        for(let k=0;k<2;k++){
          const dy=-54+Math.sin(t*5)*4-k*40;
          path('#c4ff67',-62,dy,-62,dy+26,0,dy-5,62,dy+26,62,dy,0,dy-33)
        }
        glow('',0);
      }else{
        oval(0,0,123,18,'#08082599');
        box(-104,-28,208,30,'#171328',6);
        g.translate(0,-16);panel(229,137);
        oval(0,-69,55,55,'#8d2349');oval(0,-69,48,48,'#ff4c3b');
        line('#fff4d2',15,-24,-93,24,-45);line('#fff4d2',15,24,-93,-24,-45)
      }
      g.restore()
    }
  }
  g.restore()
}
function runner(t,lane,crouch,lean,hit){
  const step=Math.sin(t*12), head=3*Math.sin(t*24);
  g.save();g.translate(500+lane*251,495);
  oval(0,2,76,13,'#09082499');oval(0,2,47,7,'#08081c');
  if(hit)g.translate(Math.sin(t*54)*5,-9);
  g.scale(1+crouch*.16,1-crouch*.49);
  g.rotate(.14*lean);
  // 보폭에 따라 양발 높이를 다르게 그린다.
  for(let side of [-1,1]){
    let stride=side*step, x=side*17+side*crouch*18,y=-15-Math.max(0,stride)*23;
    line('#090d28',22,side*12,-48,x,-29,x,y);
    line('#6583bb',11,side*12,-48,x,-29,x,y);
    box(x-15,y-9,30,26,'#101537',9);box(x-12,y-8,24,16,'#dceeff',6);
    box(x-11,y+6,22,6,'#36d7e0',3);
  }
  g.translate(0,head);
  box(-29,-95,58,59,'#111434',18);box(-25,-95,50,53,'#91a7d9',14);
  for(let side of [-1,1]){
    let x=side*(39+crouch*16),y=-65+step*side*14;
    line('#0d1132',21,side*24,-83,side*39,-71,x,y);
    line('#ffffff',11,side*24,-83,side*39,-71,x,y);
    box(x-13,y-8,26,26,'#10152e',9);box(x-10,y-6,20,18,'#ff8751',7);
    box(x-9,y-5,18,6,'#ffd08b',3);
  }
  box(-21,-84,42,37,'#162049',9);box(-16,-79,32,26,'#314f7e',6);
  glow('#35d9f6',12);path('#80fffd',-11,-62,0,-73,11,-62,11,-56,0,-65,-11,-56);glow('',0);
  const s=Math.sin(t*10)*6;
  path('#dd354c',0,-92,-37,-87,-64,-99+s,-87,-94+s,-76,-84+s,-83,-77+s,-62,-83+s,-31,-71,2,-83);
  path('#ff864b',-6,-92,-33,-90,-64,-101+s,-87,-94+s,-78,-90+s,-67,-94+s,-35,-81,-4,-85);
  box(-30,-99,60,17,'#ff673f',7);box(-24,-91,43,5,'#ffb24f',2);
  // 둥근 헬멧과 후면 표시등
  box(-46,-167,92,79,'#111537',33);
  box(-42,-163,84,70,grad(-163,70,'#ffffff','#f6fbff','#a7bde9','#5772ad'),29);
  box(-35,-144,70,46,'#101938',21);box(-31,-140,62,36,grad(-140,36,'#3c5a8a','#0b1437'),17);
  for(let side of [-1,1]){
    box(side*41-7,-134,14,29,'#162344',6);
    box(side*43-5,-131,10,21,'#ff9050',5);
    glow('#5dfbff',10);box(side*13-4,-128,8,16,hit?'#ff684d':'#6bfff4',4);glow('',0)
  }
  box(-19,-158,36,4,'#ffffff',2);box(-7,-156,14,8,'#fe7e47',4);
  g.restore()
}
function drawScene(t,target,depth,lane,duck,lean,hit){
  road(t);
  if(depth<=1)obstacle(target,depth,t);
  runner(t,lane,duck,lean,hit);
  if(depth>1 && depth<2.5)obstacle(target,depth,t);
  if(hit)box(0,0,1000,600,'#ff20432f');
}

