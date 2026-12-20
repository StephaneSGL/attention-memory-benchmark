#import "style.typ": *

// Fixed-width, numeric-first table layout. Titles, units and precision follow the data.
#let report-table(num, caption, rows) = block(width: 100%, breakable: false, above: 8pt, below: 8pt)[
  #set text(size: 8.97pt)
  #set par(leading: 4.4pt, justify: false)
  _Table #num._ #caption
  #v(4.5pt)
  #layout(size => {
    let n = rows.first().len()
    assert(rows.all(row => row.len() == n))
    let vals = rows.enumerate().map(((i,row)) => row.map(c => if i==0 { strong(c) } else { c }))
    set text(size: 8.5pt)
    let widths = range(n).map(j => calc.max(..vals.map(row => measure(row.at(j)).width)))
    let sum = widths.sum()
    let k = calc.min(1, (size.width - (n - 1) * 4pt)/sum)
    let pad = (size.width - k * sum)/(n - 1)
    let vals = vals.flatten().map(c => text(size: 8.5pt * k, c))
    set par(leading: 2pt)
    table(columns: (1fr,) + (auto,) * (n - 1),
      inset: (x, y) => (left: if x == 0 {0pt} else {pad - 0.3pt}, right: 0pt, y: 2.45pt),
      align: (x,y) => if x == 0 {left} else {right}, stroke: none,
      table.hline(stroke: 0.7pt + ink), table.header(..vals.slice(0,n)),
      table.hline(stroke: 0.4pt + ink), ..vals.slice(n), table.hline(stroke: 0.7pt + ink))
  })
]
#let interval-plot(data, ticks, lim, margin: none) = {
  let high = 17pt * data.len()
  let right-label = data.first().len() == 5
  let start = 51pt
  let span = if right-label {112pt} else {174pt}
  let axis(v) = start + (v + lim)/(2 * lim) * span
  block(width: 100%, height: high+13pt, {
    set text(font: sans, size: 7.3pt)
    set par(justify:false)
    if margin != none {
      place(dx: axis(-margin), rect(width: axis(margin) - axis(-margin), height: high,
        fill: if dark {rgb("#11282b")} else {rgb("#e0f2f1")}, stroke:none))
    }
    for (v,lab) in ticks {
      place(dx: axis(v), line(end:(0pt,high), stroke: if v == 0 {0.6pt+ink} else {0.32pt+rule}))
      place(dx: axis(v)-11pt, dy: high+3pt, box(width:22pt,align(center,text(fill:muted,lab))))
    }
    for (i,d) in data.enumerate() {
      let y = i * 17pt + 8.5pt
      let col = if i == 0 {accent} else {green}
      place(dy:y - 2.6pt, text(weight:"bold", d.at(0)))
      let (low,mid,high) = d.slice(1,4)
      assert(-lim <= low and low <= mid and mid <= high and high <= lim)
      place(dx:axis(low),dy:y,line(length: axis(high) - axis(low),stroke:1.35pt+col))
      for x in (low,high) {
        place(dx:axis(x),dy:y - 2.5pt,line(end:(0pt,5pt),stroke:0.9pt+col))
      }
      place(dx:axis(mid)-2.4pt,dy:y - 2.4pt,circle(radius:2.4pt,stroke:0.3pt+bg,fill:col))
      if right-label {place(right, dy:y - 2.6pt, text(size:7pt,d.last()))}
    }
  })
}
#let route(tone, label, nodes) = {
  set text(font:sans, size:8.5pt)
  set par(justify:false,leading:3pt)
  let cell(x) = box(width: 100%, stroke: 0.55pt + tone, fill: bg, radius: 3pt, inset:(x:3pt,y:5pt), align(center,x))
  let arrow = box(width: 17pt, height: 7pt, {
    place(dx: 1pt, dy: 3pt, line(length: 14pt, stroke: 0.65pt + muted))
    place(dx: 12pt, dy: 1pt, polygon((0pt,0pt),(4.5pt,2pt),(0pt,4pt),fill:muted,stroke:none))
  })
  block(width:100%,fill:color.mix((tone,12%),(bg,88%)), radius:4pt, stroke:0.5pt+tone,inset:6pt)[
    #align(left,text(fill:tone,weight:"bold",label))
    #v(5pt)
    #grid(columns: (1fr,17pt,1fr,17pt,1fr),align: center+horizon,cell(nodes.at(0)),arrow,cell(nodes.at(1)),arrow,cell(nodes.at(2)))
  ]
}
#let finish() = block(breakable:false, above:10pt)[
  #set text(size:8.5pt, fill:muted)
  #set par(leading:4.35pt)
  #line(length:100%,stroke:0.4pt+ink)
  #v(1pt)
  © 2026 Stephane LEOPOLD / #link("https://creativecommons.org/licenses/by/4.0/")[CC BY 4.0] \
  Stephane LEOPOLD and AI assisted
]
