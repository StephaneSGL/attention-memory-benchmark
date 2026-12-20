"""Render the same vector graphics as the paper. Requires typst==0.15.2 and Poppler."""
from pathlib import Path
import subprocess
import tempfile
import typst

here=Path(__file__).resolve().parent
assets=here.parent/'assets'
assets.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=here) as temp:
    for func,h,name in [('capacity',112,'study-16'),('latency',120,'study-16-latency')]:
        for theme,suffix in (('white',''),('black','-black')):
            source=f'''#import "../style.typ": *
#import "../16-figures.typ": {func}
#set page(width: 514pt, height: {h+28}pt, margin:14pt, fill:bg)
#set text(fill:ink, font:serif)
#set par(spacing:0pt)
#{func}()'''
            src=Path(temp)/'panel.typ'
            src.write_text(source,encoding='utf-8')
            pdf,warnings=typst.compile_with_warnings(str(src),root=str(here),sys_inputs={'theme':theme},timestamp=1797724800)
            if warnings:
                raise RuntimeError(warnings)
            sheet=src.with_suffix('.pdf')
            sheet.write_bytes(pdf)
            dest=assets/(name+suffix)
            subprocess.run(['pdftoppm','-png','-singlefile','-r','288',str(sheet),str(dest)],check=True)
            print(dest.with_suffix('.png').name)
