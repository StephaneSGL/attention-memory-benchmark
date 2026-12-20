// Study 16. All positions and values come from the checked numerical evidence.
#import "style.typ": *
#let measured = json("16-plot.json")
#let names = ("Mixed", "INT8", "FP8")
#let series = (amber, accent, green)
#let label(x, y, s, w: 48, size: 8, color: ink, bold: false, side: left) = {
  place(top + left, dx: x * 1pt, dy: y * 1pt, block(width: w * 1pt)[
    #set align(side)
    #set text(font: sans, size: size * 1pt, weight: if bold {"bold"} else {"regular"},
      top-edge: "cap-height", bottom-edge: "baseline", fill: color, hyphenate: false)
    #set par(justify: false, leading: 3pt)
    #s
  ])
}
#let tick(x,y,h, dashed: false) = place(top + left, dx: x * 1pt, dy: y * 1pt,
  line(angle: 90deg, length: h * 1pt, stroke: if dashed {(paint: ink, thickness: 0.85pt, dash: "dashed")} else {0.35pt + rule}))
#let mark(x,y,c,i,r: 2.1) = {
  let s = 2 * r * 1pt
  place(top + left, dx: (x - r) * 1pt, dy: (y - r) * 1pt, if i == 0 {
    square(size: s, fill: c)
  } else if i == 1 {
    circle(radius: s / 2, fill: c)
  } else {
    rotate(45deg, square(size: s * 0.89, fill: c))
  })
}
#let capacity() = block(width: 486pt, height: 112pt, fill: bg, breakable: false, clip: false)[
  #label(0,2,[A   Cache supply per GPU],w: 225,size: 9.2,bold: true)
  #label(252,2,[B   Five requests submitted together],w: 232,size: 9.2,bold: true)
  #label(0,16,[32-token blocks],w: 92,size: 7.7,color: muted)
  #label(105,16,[645 needed for five],w: 96,size: 7.7,color: muted,side: right)
  #label(252,16,[Output tokens/s, including prompt processing],w: 233,size: 7.7,color: muted)
  #tick(243,0,108)
  #for count in (0,200,400,600) {
    let x=42+162*count/700
    tick(x,31,61)
    label(x - 12,99,str(count),w: 24,side: center,size: 7.3,color: muted)
  }
  #for v in (1.75,1.80,1.85,1.90) {
    let x=296+151*(v - 1.75)/0.17
    tick(x,31,61)
    let val=if v == 1.8 {"1.80"} else if v == 1.9 {"1.90"} else {str(v)}
    label(x - 12,99,val,w: 24,side: center,size: 7.3,color: muted)
  }
  #for (i,d) in measured.enumerate() {
    let y=41+i*21
    let c=series.at(i)
    label(0,y - 3,names.at(i),w:38,bold:true)
    place(top + left, dx: 42pt, dy: (y - 4.6) * 1pt, rect(width: (162*d.blocks/700)*1pt,height:9.2pt,fill:c))
    label(207,y - 3,str(d.blocks),w:24,bold:true,side:right)
    label(252,y - 3,names.at(i),w:38,bold:true)
    let scale(v)=296+151*(v - 1.75)/0.17
    let placed=()
    for t in d.trials.sorted() {
      let x=scale(t)
      let offset=(0,-5,5,-8,8,-2,2).find(dy=>placed.all(p=>calc.pow(p.at(0) - x,2)+calc.pow(p.at(1) - dy,2)>21))
      assert(offset!=none)
      placed.push((x,offset))
      mark(x,y+offset,c,i,r:2.1)
    }
    let avg=str(calc.round(d.rates.at(2),digits:3))
    label(449,y - 3,avg+"0"*(5 - avg.len()),w:36,side:right,bold:true,color:c)
  }
  #let threshold=42+162*645/700
  #place(top+left,dx:threshold*1pt,dy:28pt,line(angle:90deg,length:65pt,stroke:2pt+bg))
  #tick(threshold,28,65,dashed:true)
]
#let latency() = block(width:486pt,height:120pt,fill:bg,breakable:false)[
  #label(0,2,[First visible text by response order],w: 240,size: 9.2,bold: true)
  #label(242,3,[Median of six batches, seconds after submission],w: 244,side:right,size:7.8,color:muted)
  #for v in (0,5,10,15,20,25,30,35,40,45) {
    let x=53+420*v/45
    tick(x,20,82)
    label(x - 12,108,str(v),w:24,side:center,size:7.3,color:muted)
  }
  #for (i,d) in measured.enumerate() {
    let y=38+i*29
    let c=series.at(i)
    label(0,y - 3,names.at(i),w:46,bold:true)
    place(top + left, dx:53pt,dy:y*1pt,
      line(length: (420*d.rank_seconds.at(4)/45)*1pt,stroke:0.75pt+c))
    for (j,v) in d.rank_seconds.enumerate() {
      let x=53+420*v/45
      mark(x,y,c,i,r:2.7)
      let n=str(calc.round(v,digits:2))
      let s=n+"0"*(2 - n.split(".").last().len())
      place(top + left,dx:(x - 11)*1pt,dy:(y - 14)*1pt,rect(width:22pt,height:8pt,fill:bg))
      label(x - 15,y - 13,s,w:30,size:7.5,bold:j==4,side:center,color:if j==4 {c} else {ink})
    }
  }
]
