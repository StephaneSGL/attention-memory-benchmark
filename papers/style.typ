// Research paper layout. Both PDF editions are typeset from the same source.
#let theme = sys.inputs.at("theme", default: "white")
#assert(theme in ("white", "black"), message: "Use theme=white or theme=black.")
#let dark = theme == "black"
#let bg = if dark { black } else { white }
#let ink = if dark { rgb("#ececec") } else { rgb("#111111") }
#let muted = if dark { rgb("#c0c3ca") } else { rgb("#41464d") }
#let rule = if dark { rgb("#8a929b") } else { rgb("#717881") }
#let accent = if dark { rgb("#98bcfc") } else { rgb("#234d8e") }
#let red = if dark { rgb("#ffa7a3") } else { rgb("#9d3438") }
#let green = if dark { rgb("#8ad8bf") } else { rgb("#00664e") }
#let amber = if dark { rgb("#f8c46b") } else { rgb("#845200") }
#let panel = if dark { rgb("#17191c") } else { rgb("#f4f6f9") }
#let sans = "Liberation Sans"
#let serif = "Nimbus Roman"
#let caps(body) = {
  set text(weight: "bold", tracking: 0.044em)
  show regex("\p{Ll}+"): x => text(size: 0.8em, upper(x.text))
  body
}
#let paper(title: none, short: none, author: none, info: none, abstract: none, lang: "en", body) = {
  set document(title: title, author: if type(author) == str { author } else if author.has("text") {author.text} else {none}, date: none)
  set text(font: serif, size: 9.963pt, fill: ink, lang: lang, top-edge: "cap-height", bottom-edge: "baseline")
  set smartquote(enabled: false)
  set page(width: 612pt, height: 792pt, margin: (left: 55.44pt, right: 70.56pt, top: 72pt, bottom: 84pt),
    columns: 2, fill: bg, header-ascent: 8pt,
    header: context if counter(page).get().first() > 1 {
      set text(size: 8.97pt, weight: "bold")
      align(center, if short == none {title} else {short})
      v(2.4pt)
      line(length: 100%, stroke: 0.62pt + ink)
    },
    footer: context if counter(page).final().first() > 1 {
      align(center, text(size: 9pt, counter(page).display("1")))
    })
  set columns(gutter: 18pt)
  set par(leading: 5.36pt, spacing: 6.3pt, justify: true)
  set heading(numbering: "1.1")
  show heading: it => {
    let major = it.level == 1
    block(above: if major {13pt} else {10pt}, below: if major {8.5pt} else {6pt},
        sticky: true, breakable: false, width: 100%)[
      #set par(justify: false, leading: 4.2pt)
      #set text(size: if major {11.955pt} else {10pt}, weight: "bold", hyphenate: false)
      #let head = if major {caps(it.body)} else {it.body}
      #if it.numbering == none {head} else {
        grid(columns: (auto, 1fr), gutter: if major {12pt} else {6pt}, context counter(heading).display(), head)
      }
    ]
  }
  show link: set text(fill: accent)
  show raw: set text(size: 8.4pt)
  show figure.caption: set text(size: 8.97pt)
  show figure.caption: set par(leading: 4.7pt, justify: true)
  show figure.caption: it => block(width: 100%, align(left)[
    #if it.numbering != none {emph[#it.supplement~#context it.counter.display(it.numbering).] + [ ]}#it.body
  ])
  set figure(gap: 7pt)
  set table(inset: (x: 3pt, y: 3pt), stroke: (x: none, y: 0.45pt + rule))
  show table: set text(size: 8.6pt)
  show table: set par(leading: 3.5pt, justify: false)
  place(top + center, scope: "parent", float: true, clearance: 18pt, block(width: 100%)[
    #set par(justify: false, leading: 8.3pt, spacing: 0pt)
    #line(length: 100%, stroke: 1.65pt + ink)
    #v(17.5pt)
    #align(center, text(14.346pt, hyphenate: false, caps(title)))
    #v(16.2pt)
    #line(length: 100%, stroke: 0.87pt + ink)
    #v(19pt)
    #align(center, text(10pt, weight: "bold", author))
    #if info != none {
      v(6pt)
      align(center, text(9.4pt, info))
    }
    #if abstract != none {
      v(22pt)
      align(center, text(11.955pt, caps(if lang == "fr" {[Résumé]} else {[Abstract]})))
      v(6.5pt)
      block(width: 100%, inset: (x: 19.93pt))[
        #set align(left)
        #set par(justify: true, leading: 5.36pt)
        #abstract
      ]
    }
  ])
  body
}
