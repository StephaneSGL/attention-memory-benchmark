#import "style.typ": ink, muted, accent, red, rule, bg, sans

// Place captions above tables. Use just the two outside rules and a header rule.
#let study-table(n, number, caption, compact: false, ..data) = block(
  width: 100%, breakable: false, above: if compact { 6pt } else { 9pt }, below: if compact { 6pt } else { 9pt },
)[
  #set text(size: 9pt)
  #set par(leading: if compact { 3.65pt } else { 4.35pt }, spacing: 0pt)
  #emph[Table #number.] #caption
  #v(3pt)
  #layout(size => {
    let cells = data.pos()
    assert(calc.rem(cells.len(), n) == 0)
    let rows = calc.div-euclid(cells.len(), n)
    let items = cells.enumerate().map(((i, c)) => if i < n { strong(c) } else { c })
    set text(size: 8.5pt)
    let measures = range(n).map(x => calc.max(..range(rows).map(y => measure(items.at(y*n+x)).width)))
    let sum = measures.sum()
    let factor = calc.min(1, (size.width - (n - 1) * 4.4pt) / sum)
    let pad = (size.width - factor * sum) / (n - 1)
    items = items.map(c => text(size: 8.5pt * factor, c))
    set par(leading: 1.8pt)
    table(
      columns: (1fr,) + (auto,) * (n - 1),
      inset: (x, y) => (left: if x == 0 { 0pt } else { pad - 0.3pt }, right: 0pt, y: if compact { 1.65pt } else { 2.2pt }),
      align: (x, y) => if x == 0 { left } else { right },
      stroke: none,
      table.hline(stroke: 0.68pt + ink),
      table.header(..items.slice(0, n)),
      table.hline(stroke: 0.4pt + ink),
      ..items.slice(n),
      table.hline(stroke: 0.68pt + ink),
    )
  })
]

#let study-note(label, body) = block(above: 6pt, below: 6pt)[
  #strong(label) #h(2pt) #body
]
#let study-detail(body) = block(above: 6pt, below: 6pt)[
  #set text(9pt)
  #set par(leading: 4.35pt)
  #body
]
#let study-credit() = block(breakable: false, above: 10pt)[
  #set text(size: 8.5pt, fill: muted)
  #set par(leading: 4.35pt)
  #line(length: 100%, stroke: 0.4pt + ink)
  #v(1pt)
  Attribution / © 2026 Stephane LEOPOLD #h(3pt) · #h(3pt)
  #link("https://creativecommons.org/licenses/by/4.0/")[CC BY 4.0] #linebreak()
  Stephane LEOPOLD and AI assisted
]

// Both plots use the underlying published measurements and remain vector graphics.
#let routing-plot(..intervals) = block(width: 234pt, height: 131pt, {
  set text(font: sans, size: 7.3pt, fill: ink)
  set par(leading: 1pt, justify: false)
  let x(v) = 59pt + (v + 3) * 52pt
  let label(x, y, t) = place(top + left, dx: x, dy: y, t)
  let segment(x1,y1,x2,y2,stroke) = place(top+left,line(start:(x1,y1), end:(x2,y2),stroke:stroke))
  let marker(x,y,c,round) = label(x - 2.25pt,y - 2.25pt, if round {
    circle(radius: 2.25pt, fill: c)
  } else {
    rect(width: 4.5pt, height: 4.5pt, fill: c)
  })
  let variants = (accent, red)
  marker(9pt,4pt,variants.first(),true)
  label(14pt,1.5pt,[Guided minus Fixed])
  marker(102pt,4pt,variants.last(),false)
  label(107pt,1.5pt,[Guided minus random mean])
  for i in range(-6,1) {
    let v = i / 2
    let xpos = x(v)
    segment(xpos,15pt,xpos,96pt, if i == 0 {(paint:ink,thickness:0.65pt,dash:"dashed")} else {0.35pt + rule})
    label(xpos - 10pt,100pt,box(width:20pt,align(center, str(v).replace("-", "−").replace(".0", ""))))
  }
  segment(54pt,15pt,54pt,96pt,0.5pt+ink)
  segment(54pt,96pt,227pt,96pt,0.5pt+ink)
  for (i,t) in ("ARC-Challenge", "GSM8K", "Pooled").enumerate() {
    label(0pt,26pt + i * 27pt,box(width:50pt, align(right,text(size: 6.85pt,t))))
    for k in (0,1) {
      let (v,lo,hi) = intervals.pos().at(i*2+k)
      let y = 24pt + i * 27pt + k*9pt
      let c = variants.at(k)
      segment(x(lo),y,x(hi),y,0.95pt+c)
      for j in (lo,hi) { segment(x(j),y - 2pt,x(j),y + 2pt,0.85pt+c) }
      marker(x(v),y,c,k==0)
    }
  }
  label(0pt,112pt,box(width:234pt, align(center,[Change in the share of expert sets that differ from Native #linebreak() (percentage points)])))
})
#let storage-plot(..values) = block(width: 234pt, height: 137pt, {
  set text(font: sans, size: 7.3pt, fill: ink)
  set par(leading: 1pt, justify: false)
  let x(t) = 34pt + t / 4096 * 189pt
  let y(v) = 18pt + (41.25 - v) * 53pt
  let label(x, y, t) = place(top + left, dx:x, dy:y, t)
  let segment(x1,y1,x2,y2,stroke) = place(top+left,line(start:(x1,y1), end:(x2,y2),stroke:stroke))
  label(1pt,0pt,text(8pt,weight:"bold",[KV storage saved relative to BF16]))
  for (i,t) in ("41.25%", "41.00%", "40.75%", "40.50%", "40.25%", "40.00%", "39.75%").enumerate() {
    let ypos = y(41.25-i*0.25)
    label(0pt,ypos - 2.6pt,box(width:27pt,align(right,t)))
    segment(31pt,ypos,226pt,ypos,if i==5 {(paint:red,thickness:0.7pt,dash:"dashed")} else {0.4pt + rule})
  }
  segment(31pt,16pt,31pt,107pt,0.5pt + ink)
  segment(31pt,107pt,226pt,107pt,0.5pt + ink)
  for (i,t) in ("0","512","1,024","1,536","2,048","2,560","3,072","3,584","4,096").enumerate() {
    let xpos=x(i*512)
    segment(xpos,107pt,xpos,109pt,0.5pt+ink)
    label(xpos - 10.5pt,112pt,box(width:21pt,align(center,t)))
  }
  place(top+left,curve(
    curve.move((x(0),y(100*(40320*131072 - 4)/(98304*131072)))),
    ..range(16,4097,step:16).map(t => curve.line((x(t),y(100*(40320*131072 - 4)/(98304*(131072 + t)))))),
    fill:none, stroke: 1.05pt + accent,
  ))
  for (t,v) in values.pos() {
    label(x(t) - 2.2pt, y(v) - 2.2pt, circle(radius:2.2pt,fill:accent,stroke:0.45pt + bg))
  }
  label(38pt,y(41.02) - 8pt,strong[41.02%])
  label(194pt,y(40.185),strong[39.77%])
  label(40pt,y(40) - 9pt,text(fill:red)[40% target])
  label(0pt,125pt,box(width:234pt,align(center,[Tokens appended after the 131,072-token prompt])))
})
