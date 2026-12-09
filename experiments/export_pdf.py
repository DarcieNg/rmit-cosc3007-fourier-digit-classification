"""Notebook -> A4 PDF with wrapped code; honours remove-cell / hide-input tags (python export_pdf.py notebook.ipynb)."""
import sys, os, subprocess
import nbformat as nbf
from playwright.sync_api import sync_playwright

nb_path = os.path.abspath(sys.argv[1]); html = nb_path.replace(".ipynb", ".html"); pdf = nb_path.replace(".ipynb", ".pdf")

# library warnings written to stderr (e.g. absl start-up messages) are not part of the report
nb = nbf.read(nb_path, as_version=4)
for c in nb.cells:
    if c.cell_type == "code":
        c.outputs = [o for o in c.outputs if not (o.output_type == "stream" and o.name == "stderr")]
nbf.write(nb, nb_path)

# cell tags: "remove-cell" drops a cell from the PDF, "hide-input" keeps only its output (see make_report_nb.py)
subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", "--template", "classic",
                "--TagRemovePreprocessor.enabled=True",
                "--TagRemovePreprocessor.remove_cell_tags=remove-cell",
                "--TagRemovePreprocessor.remove_input_tags=hide-input", nb_path], check=True)
css = """<style>
@page{size:A4;margin:12mm}
a[href]:after{content:none!important}
html,body,main,.jp-Notebook,.jp-Cell{height:auto!important;overflow:visible!important;position:static!important}
pre,code{white-space:pre-wrap!important;word-break:break-word}
.input_area pre,.text_cell_render pre,.text_cell_render pre code{font-size:7.5pt!important;line-height:1.25!important}
.output_area pre{font-size:8pt!important;line-height:1.25!important}
div.cell,div.input,div.output_wrapper,div.output,div.output_area,div.input_area,div.text_cell_render,pre{page-break-inside:auto!important;break-inside:auto!important}
img,table,.MathJax_Display,mjx-container{page-break-inside:avoid!important;break-inside:avoid!important}
h1,h2,h3,h4{page-break-after:avoid!important;break-after:avoid!important}
.output_area table{font-size:8pt} img{max-width:100%!important}
</style>"""
content = open(html).read().replace("</head>", css + "</head>")
open(html, "w").write(content)
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(); pg.goto("file://" + html); pg.wait_for_timeout(1500)
    pg.pdf(path=pdf, format="A4", print_background=True); b.close()
print("wrote", pdf)
