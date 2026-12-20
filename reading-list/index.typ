#import "../papers/style.typ": caps, serif, sans, ink, muted, accent, bg, rule
#set document(title: [Research papers and figures],date: none)
#set page(fill: bg, width: 350pt,height: 702pt,margin:(x:18pt,top:21pt,bottom:16pt))
#set text(font: serif, size: 13.2pt, fill: ink, hyphenate: false)
#set par(leading: 4.7pt,spacing:0pt)
#let papers = json("index.json")
#let edition(url, name, dark) = link(url, block(width:66pt, height:30pt,stroke: 0.75pt + ink,fill: if dark {black} else {white}, radius:2pt,
 align(center+horizon,text(font:sans,size:10.8pt,weight:"bold",fill:if dark {white} else {black},name))))
// Keep the studies together on two pages, then the notes and other papers.
// Balance the figure pages to avoid a last page with only one entry.
#let pages = papers.filter(it => it.white.ends-with(".pdf")).chunks(7)
#let charts = papers.filter(it => it.white.ends-with(".png"))
#let figures = charts.chunks(calc.ceil(charts.len() / calc.ceil(charts.len() / 7)))
#let groups = pages + figures
#for (page, group) in groups.enumerate() {
 if page > 0 {pagebreak()}
 line(length:100%,stroke:1.55pt + ink)
 v(9pt)
 align(center,text(16pt,caps(if page < pages.len() {[Research Papers]} else {[Research Figures]})))
 v(9pt)
 line(length:100%,stroke:0.8pt + ink)
 v(10pt)
 grid(columns:(1fr,auto),text(font:sans, size:10pt,fill:muted, if page < pages.len() {[Choose a PDF background to open a paper.]} else {[Choose a background to open the full chart.]}),text(font:sans, size:10pt,weight:"bold")[#(page + 1) / #groups.len()])
 v(12pt)
 for row in group {
  block(width:100%, height:if group.len() == 7 {85pt} else {99pt},stroke:(top:0.43pt+rule),inset:(top:7pt))[
    #block(height:36pt,width:100%)[#row.title]
    #grid(columns:(1fr,66pt,66pt),column-gutter:8pt,align:horizon,
      text(font:sans,size:9.6pt,weight:"bold",fill:accent)[#row.category],
      edition(row.white,"White",false),edition(row.black,"Black",true))
  ]
 }
}
