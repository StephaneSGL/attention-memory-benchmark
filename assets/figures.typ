// Measured values are supplied by build_figures.py from the publication tables.
#import "../papers/style.typ": bg, ink, muted, accent, green, red, rule, panel, serif, sans, caps, dark
#let name = sys.inputs.chart
#let rows = json(bytes(sys.inputs.points))
#set page(width: 540pt, height: 282pt, margin: 0pt, fill: bg)
#set text(font: sans, size: 9.5pt, fill: ink, top-edge: "cap-height", bottom-edge: "baseline", hyphenate: false)
#set par(justify: false, leading: 3pt)
#set smartquote(enabled: false)
#let guide = color.mix((rule, 48%), (bg, 52%))
#let models = ("Qwen3-32B", "Mistral 24B", "Llama 70B FP8", "Qwen3-30B-A3B")
#let fmt(v, d: 2, sign: false) = {
  let n = calc.round(calc.abs(v) * calc.pow(10,d))
  let raw = str(int(n))
  while raw.len() < d+1 { raw = "0" + raw }
  let prefix = if n == 0 {""} else if v < 0 {"−"} else if sign {"+"} else {""}
  prefix + if d == 0 {raw} else {raw.slice(0,-d) + "." + raw.slice(-d)}
}
#let put(x,y,obj) = place(top+left,dx:x*1pt,dy:y*1pt,obj)
#let label(x,y,t,a:left,s:9.5,c:ink,b:false,font:sans) = context {
  let obj = text(font:font,size:s*1pt,weight:if b {"bold"} else {"regular"},fill:c,t)
  let dim = measure(obj)
  let dx = if a == left {0pt} else if a == center {dim.width / 2} else {dim.width}
  assert(x*1pt - dx >= 4pt and x*1pt - dx + dim.width <= 536pt, message:repr(t))
  place(top+left,dx:x*1pt - dx,dy:y*1pt - dim.height / 2,obj)
}
#let mid(x,y,t,..opts) = label(x,y,t,a:center,..opts)
#let end(x,y,t,..opts) = label(x,y,t,a:right,..opts)
#let seg(x1,y1,x2,y2,c:guide,l:0.45,dash:false) = place(top+left,line(
  start:(x1*1pt,y1*1pt),end:(x2*1pt,y2*1pt),
  stroke: (paint:c,thickness:l*1pt,dash:if dash {"dashed"} else {none})))
#let bar(x,y,w,h,c) = if w > 0 {put(x,y - h/2,rect(width:w*1pt,height:h*1pt,fill:c,stroke:none))}
#let dot(x,y,c,round:true) = put(x - 3.25,y - 3.25,if round {
  circle(radius:3.25pt,fill:c,stroke:0.7pt + bg)
} else {
  rect(width:6.5pt,height:6.5pt,fill:c,stroke:0.7pt + bg)
})
#let frame(study,title,subtitle,note) = {
  seg(16,12,524,12,c:ink,l:1.2)
  mid(270,26,caps(title),font:serif,s:15)
  seg(16,40,524,40,c:ink,l:0.7)
  mid(270,54,subtitle,s:10.4,font:serif)
  seg(16,240,524,240,c:ink,l:0.65)
  label(16,251,note,font:serif,s:9.8)
  label(16,267,[One Key per Pair #h(4pt) / #h(4pt) Study #study],font:serif,b:true,s:9.6)
  end(524,267,[Stephane LEOPOLD #h(3pt) · #h(3pt) CC BY 4.0],font:serif,s:9.6,c:muted)
}
#let interval(scale,y,triple,c,round:true) = {
  let (v,lo,hi) = triple
  seg(scale(lo),y,scale(hi),y,c:c,l:1.35)
  for t in (lo,hi) {seg(scale(t),y - 4,scale(t),y + 4,c:c,l:1.15)}
  dot(scale(v),y,c,round:round)
}
#let track(x,y,w,frac,c,reverse:false,h:9) = {
  assert(0 <= frac and frac <= 1)
  bar(x,y,w,h,panel)
  bar(if reverse {x + w * (1 - frac)} else {x},y,w*frac,h,c)
}
#if name == "paired-results" {
  frame(3,[Which answers changed?],
    [Each row compares the same 256 answers against native attention (138 correct).],
    [Each of four models answered 64 questions. A correct answer required the exact integer and a normal stop.])
  for (x,t) in ((16,"Selection rule"),(128,"Layers")) {label(x,75,t,b:true)}
  mid(260,75,[Lost],c:red,b:true)
  mid(391,75,[Gained],c:green,b:true)
  end(524,75,[Correct],b:true)
  seg(16,84,524,84,c:ink)
  seg(16,157,524,157,c:rule)
  for (i,(lost,won,total)) in rows.enumerate() {
    let y = 97 + i * 22 + if i > 2 {10} else {0}
    let k = calc.rem(i,3)
    label(16,y,("Alternating","R058","R059").at(k),b:k == 2,s:10.4)
    mid(142,y,if i < 3 {"1"} else {"5"},s:10.4)
    bar(332 - 14 * lost,y,14 * lost,10,red)
    bar(332,y,14 * won,10,green)
    end(327 - 14 * lost,y,str(lost),b:true,c:red)
    label(337 + 14 * won,y,str(won),b:true,c:green)
    end(524,y,str(total),s:10.8,b:true)
  }
  seg(332,84,332,230,c:ink,l:0.6)
} else if name == "physical-cache" {
  frame(4,[Less memory after prefill, lower overall throughput],
    [Five layers changed per model. The same 64 questions ran on each RTX PRO 6000 Blackwell.],
    [All changes are relative to native attention. Throughput includes prefill, packing and decoding.])
  label(16,77,[Model],b:true)
  mid(171,77,[Whole KV cache saved],b:true)
  mid(308,77,[Live memory saved],b:true)
  mid(458,77,[Throughput change],b:true)
  seg(16,87,524,87,c:ink)
  for (i,(cache,live,rate)) in rows.enumerate() {
    let y = 105 + i*32
    label(16,y,models.at(i),b:true,s:9.4)
    track(111,y,78,cache/5,accent)
    end(228,y,fmt(cache)+"%",b:true,c:accent)
    track(246,y,78,live/10,green)
    end(378,y,fmt(live)+" MiB",b:true,c:green)
    track(395,y,82,-rate/5,red,reverse:true)
    end(524,y,fmt(rate)+"%",b:true,c:red)
  }
  for (x,w,t) in ((111,78,"5%"),(246,78,"10 MiB"),(395,82,"0%")) {
    seg(x,216,x+w,216,c:muted)
    label(x,225,if x==395 {"−5%"} else {"0"},s:8.6,c:muted)
    end(x+w,225,t,s:8.6,c:muted)
  }
} else if name == "32k-results" {
  frame(5,[Cache savings came with lower throughput],
    [At 32,736 tokens, packing all layers cut cache storage after prefill by 49.76% including weights for retained entries.],
    [RTX PRO 6000 Blackwell. Timing covers prefill, selection, packing and 31 fixed decode steps. Scoring was separate.])
  label(16,77,[Checkpoint],b:true)
  mid(178,77,[Peak GPU allocation (GiB)],b:true)
  mid(312,77,[Correct out of 8],b:true)
  mid(456,77,[Overall throughput],b:true)
  seg(16,86,524,86,c:ink)
  for (i,(base,packed,a,b,rate)) in rows.enumerate() {
    let y = 102 + i*31
    label(16,y,models.at(i),b:true,s:9.4)
    for (dy,memory,score,c) in ((-5.3,base,a,muted),(5.3,packed,b,accent)) {
      track(111,y+dy,98,memory/96,c,h:7)
      end(244,y+dy,fmt(memory),s:9.1,b:true,c:c)
      track(273,y+dy,74,score/8,c,h:7)
      end(360,y+dy,str(score),s:9.1,b:true,c:c)
    }
    track(392,y,91,-rate/30,red,reverse:true)
    end(524,y,fmt(rate,d:1)+"%",b:true,c:red)
  }
  seg(16,212,524,212)
  for (x,c,t) in ((20,muted,"Native"),(113,accent,"Packed"),(203,red,"Throughput loss vs. native")) {
    bar(x,225,13,6,c)
    label(x+18,225,t,s:9.2)
  }
  end(524,225,[Full scales of 96 GiB, 8 answers and 30%],s:8.7,c:muted)
} else if name == "router-sensitivity" {
  frame(6,[Which layers changed expert selection most often?],
    [Qwen3-30B-A3B mixture of experts. Each bar counts changes to the set of eight experts in 192 calibration steps.],
    [We perturbed each layer separately. Router weight changes broke ties, followed by layer index.])
  let (counts,keep,fixed) = rows
  let x(k) = 41 + k*10.1
  let y(v) = 192 - 4.3*v
  for i in range(0,26,step:5) {
    seg(35,y(i),522,y(i),c:if i == 0 {ink} else {guide})
    end(30,y(i),str(i),s:8.5)
  }
  for (i,v) in counts.enumerate() {
    let c = if i in keep {accent} else {rule}
    bar(x(i)-3.7,(192 + y(v))/2,7.4,192 - y(v),c)
    if i in keep {mid(x(i),y(v) - 6,box(fill:bg,inset:0.65pt,str(v)),c:c,b:true,s:8.4)}
    if i in fixed {bar(x(i) - 2.4,197.5,4.8,4.8,red)}
    mid(x(i),207,str(i),s:7.6,c:ink)
  }
  for (x,c,t) in ((18,accent,"Guided BF16 layers"),(149,rule,"INT8 in Guided cache"),(289,red,"Fixed BF16 layers")) {
    bar(x,226,7,7,c)
    label(x+12,226,t,s:9.2)
  }
  end(524,226,[Layer index 0–47],s:9.2,c:muted)
} else if name == "routing-effect" {
  frame(7,[Changes in expert routing],
    [Change in the share of expert sets that differ from Native (percentage points). Values below zero favor Guided.],
    [Bars show approximate 95% paired intervals. The random reference averages three fixed choices per question.])
  let x(v) = 106 + (v+3)*91
  for i in range(-6,1) {
    let v = i/2
    seg(x(v),88,x(v),215,c:if i==0 {ink} else {guide},dash:i==0)
    mid(x(v),226,fmt(v,d:1),s:8.7)
  }
  for (x,c,t,k) in ((18,accent,"Guided minus Fixed",true),(167,red,"Guided minus random mean",false)) {
    dot(x+3,75,c,round:k)
    label(x+11,75,t,s:9.5,b:true,c:c)
  }
  end(524,75,[Change [95% interval]],s:9.3,b:true)
  for (i,t) in ("ARC-Challenge","GSM8K","Pooled").enumerate() {
    let y = 109+i*42
    label(16,y,t,b:true,s:9.5)
    for k in range(2) {
      let series = rows.at(i*2+k)
      let (v,lo,hi) = series
      let c = if k == 0 {accent} else {red}
      let yy = y - 7 + k*14
      interval(x,yy,series,c,round:k==0)
      end(524,yy,fmt(v)+"   ["+fmt(lo)+", "+fmt(hi,sign:true)+"]",s:9.25,c:c)
    }
  }
  seg(99,215,390,215,c:ink)
} else if name == "long-storage" {
  frame(8,[KV storage saved relative to BF16],
    [Guided and Fixed use the same byte layout. Points show measured Guided storage. The line follows the storage equation.],
    [At 3,328 updates the saving falls just below 40%, even though the displayed value rounds to 40.00%.])
  let x(t) = 64 + t/4096*438
  let y(v) = 74 + (41.25 - v)*77
  for i in range(7) {
    let v = 41.25 - i/4
    end(52,y(v),fmt(v)+"%",s:9.3)
    seg(57,y(v),510,y(v),c:if i==5 {red} else {guide},dash:i==5,l:if i==5 {0.8} else {0.4})
  }
  seg(57,72,57,203,c:ink)
  seg(57,203,510,203,c:ink)
  for (i,t) in ("0","512","1,024","1,536","2,048","2,560","3,072","3,584","4,096").enumerate() {
    let xx=x(i*512)
    seg(xx,203,xx,206,c:ink)
    mid(xx,213,t,s:9)
  }
  mid(283,230,[Tokens appended after the 131,072-token prompt],s:10)
  let coord(t) = (x(t)*1pt,y(100*(40320*131072 - 4)/(98304*(131072+t)))*1pt)
  put(0,0,curve(curve.move(coord(0)),..range(16,4097,step:16).map(t => curve.line(coord(t))),
    fill:none,stroke:1.3pt+accent))
  for (t,v) in rows {dot(x(t),y(v),accent)}
  label(69,83,fmt(rows.first().last())+"%",b:true,c:accent)
  end(501,195,fmt(rows.last().last())+"%",b:true,c:accent)
  label(69,162,[40% target],b:true,c:red)
} else if name == "study-15" {
  frame(15,[Cache storage and reading accuracy],
    [Qwen3-30B-A3B-Instruct-2507 used the same BF16 model weights in both configurations.],
    [The short test used 4,883 questions on 1,389 passages. A subset of 640 questions also appeared in 160 longer files.])
  let (bytes,intervals) = rows
  seg(216,68,216,231,c:rule)
  mid(110,77,[(a) Cache bytes per token],font:serif,b:true,s:12)
  mid(374,77,[(b) Change in accuracy],font:serif,b:true,s:12)
  mid(374,93,[Fixed minus BF16, 95% intervals in percentage points],s:9)
  for (i,t) in ("Original BF16","Fixed mixed INT8").enumerate() {
    let y = 112 + i*50
    let c = if i == 0 {muted} else {accent}
    let v = bytes.at(i)
    label(16,y,t,c:c,b:true,s:10)
    end(198,y,str(v).slice(0,-3)+","+str(v).slice(-3),c:c,b:true,s:10)
    track(16,y+18,182,v/bytes.first(),c,h:13)
  }
  mid(108,210,fmt(100*(1-bytes.last()/bytes.first()))+"% fewer bytes per token",b:true,c:accent,s:10.5)
  let x(v) = 397 + 29*v
  bar(x(-1),146,58,86,if dark { color.mix((green,42%),(bg,58%)) } else { color.mix((green,15%),(bg,85%)) })
  for v in range(-4,5) {
    seg(x(v),103,x(v),189,c:if v==0 {ink} else {guide},l:if v==0 {0.75} else {0.4})
    mid(x(v),199,fmt(v,d:0,sign:true),s:9.1)
  }
  for (i,t) in ("Short","Over 32K").enumerate() {
    let y=120 + i*42
    let (v,lo,hi) = intervals.at(i)
    let d = if i == 0 {2} else {3}
    label(226,y,t,b:true,s:9.4)
    interval(x,y,intervals.at(i),accent)
    mid(397,y+14,box(fill:bg,inset:1.7pt,fmt(v)+" ["+fmt(lo,d:d)+", "+fmt(hi,d:d,sign:true)+"]"),s:8.7,c:ink)
  }
  mid(374,220,[Shading marks the ±1 point range.],s:9.4,c:muted)
} else {
  panic("Unknown figure")
}
