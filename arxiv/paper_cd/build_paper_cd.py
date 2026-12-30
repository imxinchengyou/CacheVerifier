"""Build arXiv LaTeX for the D+C paper from PAPER_CD_ARXIV_EN.md.
Usage: python build_paper_cd.py PAPER_CD_ARXIV_EN.md paper_cd.tex <path/to/PAPER_EN.tex>   (preamble source)
Needs pypandoc_binary. Compile with pdflatex twice."""
import re
import sys

import pypandoc

FMT = ('markdown+smart+lists_without_preceding_blankline+autolink_bare_uris+tex_math_dollars-raw_tex'
       '-implicit_figures-subscript-superscript-citations-fancy_lists-example_lists-definition_lists')
src, out, pre_src = sys.argv[1:4]
md = open(src, encoding='utf-8').read()

# ---- light math markup: short symbols with subscripts -> inline math --------------------------
md = md.replace('λ̂', '$\\hat{\\lambda}$').replace('R̂_n', '$\\hat{R}_n$').replace('served_λ', '$\\mathrm{served}_\\lambda$')
md = md.replace('L* ', '$L^*$ ').replace('L*)', '$L^*$)')
SUB = re.compile(r"(?<![A-Za-z_`$\\])([A-Za-zÂ-ÿĈα-ωΣΩ]{1,2}'?)_(\{[^}]{1,20}\}|[A-Za-z0-9α-ω]{1,5})(?![A-Za-z0-9_`])")


def mathify(line):
    if '$$' in line or line.lstrip().startswith('```') or '`' in line and line.count('`') % 2:
        return line
    parts = re.split(r'(`[^`]*`|\$[^$]*\$)', line)
    for i in range(0, len(parts), 2):
        parts[i] = SUB.sub(lambda m: '$' + m.group(1) + '_{' + m.group(2).strip('{}') + '}$', parts[i])
    return ''.join(parts)


md = '\n'.join(mathify(l) for l in md.split('\n'))

title = re.search(r'^# (.+)$', md, re.M).group(1).strip()
_dm = re.search(r'^\*(\d{4}-\d{2}-\d{2}(?: \(revised \d{4}-\d{2}-\d{2}\))?)\.?\*$', md, re.M)
assert _dm, 'date line like *2026-12-18.* not found under the title'
draft_date = _dm.group(1)
ab_start = md.index('## Abstract'); ab_end = md.index('\n## 1. Introduction')
abstract = md[ab_start + len('## Abstract'):ab_end].strip()
body = md[ab_end:]
body = re.sub(r'^(#{2,4}) (\d+(\.\d+)*)\.? ', r'\1 ', body, flags=re.M)


def conv(t, wrap='--wrap=preserve'):
    return pypandoc.convert_text(t, 'latex', format=FMT, extra_args=[wrap, '--columns=72',
                                 '--top-level-division=section', '--shift-heading-level-by=-1'])


tex_ab = pypandoc.convert_text(abstract, 'latex', format=FMT, extra_args=['--wrap=none'])

# Narrow tables get natural column widths (pandoc only wraps cells when a source line is long).
NARROW_CHARS = 92
_PIPE = re.compile(r'(?:^\|.*\|[ \t]*\n){3,}', re.M)


def _visible(cell):
    c = re.sub(r'\$[^$]*\$', 'xxxx', cell)
    return len(re.sub(r'[*_`]', '', c).strip())


narrow = []


def _stash(m):
    rows = [r.strip().strip('|').split('|') for r in m.group(0).strip('\n').split('\n')]
    widths = [max(_visible(r[k]) if k < len(r) else 0 for r in rows if not set(''.join(r)) <= set('-: ')) for k in range(len(rows[0]))]
    if sum(widths) + 3 * len(widths) > NARROW_CHARS:
        return m.group(0)
    narrow.append(m.group(0))
    return f'\nNARROWTABLE{len(narrow) - 1}ZZ\n\n'


body = _PIPE.sub(_stash, body)

# A Markdown image on its own line, ![caption](figs/x.pdf), becomes a floated figure.
_FIG = re.compile(r'^!\[(.+)\]\((figs/[^)\s]+)\)[ \t]*$', re.M)
figures = []


def _fig(m):
    figures.append((m.group(1), m.group(2)))
    return f'\nFIGUREPLACE{len(figures) - 1}ZZ\n'


body = _FIG.sub(_fig, body)
tex_body = conv(body)
for k, (cap, path) in enumerate(figures):
    stem = path.rsplit('/', 1)[-1].rsplit('.', 1)[0].replace('_', '-')
    tex_body = tex_body.replace(f'Figure {k + 1}', f'Figure~\\ref{{fig:{stem}}}')
    tex_cap = pypandoc.convert_text(cap, 'latex', format=FMT, extra_args=['--wrap=none']).strip()
    tex_body = tex_body.replace(f'FIGUREPLACE{k}ZZ', '\\begin{figure}[t]\n\\centering\n\\includegraphics[width=0.82\\linewidth]{'
                                + path + '}\n\\caption{' + tex_cap + '}\\label{fig:' + stem + '}\n\\end{figure}')
assert 'FIGUREPLACE' not in tex_body
for k, tbl in enumerate(narrow):
    tex_tbl = pypandoc.convert_text(tbl, 'latex', format=FMT, extra_args=['--wrap=none', '--columns=10000'])
    tex_body = tex_body.replace(f'NARROWTABLE{k}ZZ', tex_tbl.strip())
assert 'NARROWTABLE' not in tex_body
tex_body = re.sub(r'^\\section\{', lambda m: '\\needspace{8\\baselineskip}\n\\section{', tex_body, flags=re.M)  # no section heading stranded at a page foot
tex_body = re.sub(r'\\section\{(Competing Interests|References)\}(\\label\{[^}]*\})?', r'\\section*{\1}', tex_body)
tex_body = re.sub(r'\\section\{Appendix A\. ([^}]*)\}', lambda m: '\\clearpage\n\\appendix\n\\section{' + m.group(1) + '}', tex_body)
tex_body = re.sub(r'\\section\{Appendix [B-Z]\. ([^}]*)\}', lambda m: '\\section{' + m.group(1) + '}', tex_body)

pre = open(pre_src, encoding='utf-8').read()
pre = pre[:pre.index('\\newcommand{\\taulow}')]
pre = pre.replace('\\usepackage{hyperref}', '\\usepackage{longtable}\n\\usepackage{fvextra}\n\\usepackage{calc}\n'
                  '\\usepackage{newunicodechar}\n\\usepackage{needspace}\n\\usepackage{hyperref}')
pre = pre.replace('pdftitle={Synchronous Online Verification Gating in Semantic Caches}', 'pdftitle={' + title + '}')
pre = pre.replace('pdfauthor={Chengyou Xin}', 'pdfauthor={Chengyou Xin, Maryam Aly Mohamed Aly Abouelseoud}')
pre = pre.replace('\\textsc{Synchronous Verification Gating in Semantic Caches}', '\\textsc{Where Semantic Cache Verifiers Break}')
U = {'—': '\\textemdash', '–': '\\textendash', '−': '\\ensuremath{-}', '→': '\\ensuremath{\\rightarrow}',
     '≈': '\\ensuremath{\\approx}', '≥': '\\ensuremath{\\geq}', '≤': '\\ensuremath{\\leq}', '×': '\\ensuremath{\\times}',
     '∈': '\\ensuremath{\\in}', '§': '\\S', '…': '\\ldots', '·': '\\ensuremath{\\cdot}', '√': '\\ensuremath{\\surd}',
     '≡': '\\ensuremath{\\equiv}', '²': '\\ensuremath{^2}', '₂': '\\ensuremath{_2}', '□': '\\ensuremath{\\square}',
     '⌈': '\\ensuremath{\\lceil}', '⌉': '\\ensuremath{\\rceil}', '∧': '\\ensuremath{\\wedge}', '∝': '\\ensuremath{\\propto}',
     '⊂': '\\ensuremath{\\subset}', '∃': '\\ensuremath{\\exists}', 'ê': '\\ensuremath{\\hat{e}}', 'Ĉ': '\\ensuremath{\\hat{C}}',
     'α': '\\ensuremath{\\alpha}', 'κ': '\\ensuremath{\\kappa}', 'β': '\\ensuremath{\\beta}', 'γ': '\\ensuremath{\\gamma}', 'δ': '\\ensuremath{\\delta}',
     'ε': '\\ensuremath{\\varepsilon}', 'η': '\\ensuremath{\\eta}', 'θ': '\\ensuremath{\\theta}', 'λ': '\\ensuremath{\\lambda}',
     'π': '\\ensuremath{\\pi}', 'ρ': '\\ensuremath{\\rho}', 'σ': '\\ensuremath{\\sigma}', 'τ': '\\ensuremath{\\tau}',
     'Σ': '\\ensuremath{\\Sigma}', 'Ω': '\\ensuremath{\\Omega}'}
uni = '\n' + '\n'.join('\\newunicodechar{%s}{%s}' % kv for kv in U.items()) + r'''
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\setlength{\emergencystretch}{3em}
\newcounter{none}
\def\LTcaptype{none}
\usepackage{etoolbox}
\AtBeginEnvironment{longtable}{\small}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.55\baselineskip plus 2pt minus 1pt}
\raggedbottom
'''
head = (r'''\title{\textbf{''' + title + r'''}}
\author{Chengyou Xin\\
  {\normalsize LoopDot AI Research}
  \and
  Maryam Aly Mohamed Aly Abouelseoud\\
  {\normalsize Alexandria University}}
\date{''' + draft_date + r'''}

\begin{document}

\maketitle
\thispagestyle{plain}

\begin{abstract}
\noindent
''' + tex_ab.strip() + r'''
\end{abstract}

\begin{center}
\small\textbf{Code and experimental artifacts:} \url{https://github.com/imxinchengyou/CacheVerifier}
\end{center}
''')
t = pre + uni + head + tex_body + '\n\\end{document}\n'
t = t.replace('\\bottomrule\\noalign{}\n\\endlastfoot', '\\endlastfoot').replace('\\end{longtable}', '\\bottomrule\\noalign{}\n\\end{longtable}')  # keep the closing rule with the last row
t = t.replace('\\endhead', '\\endfirsthead') if '\\endfirsthead' not in t else t  # do not repeat table heads across pages
t = re.sub(r'\n*\\begin\{center\}\\rule\{0\.5\\linewidth\}\{0\.5pt\}\\end\{center\}\n*', '\n\n', t)
t = t.replace('\\begin{verbatim}', '\\begin{Verbatim}[breaklines,breakanywhere,fontsize=\\small]').replace('\\end{verbatim}', '\\end{Verbatim}')
t = re.sub(r'_\{(high|low|min|max|ctl|cal|lo)\}', r'_{\\mathrm{\1}}', t)


def unbreak_tables(t):
    """Turn pandoc longtables into tabulars inside a center block so a short table never splits across pages."""
    out, i = [], 0
    while True:
        j = t.find('\\begin{longtable}[]{', i)
        if j < 0:
            out.append(t[i:]); break
        out.append(t[i:j])
        k = j + len('\\begin{longtable}[]{'); depth = 1
        while depth:
            depth += {'{': 1, '}': -1}.get(t[k], 0); k += 1
        spec = t[j + len('\\begin{longtable}[]{'):k - 1]
        e = t.index('\\end{longtable}', k)
        body = re.sub(r'^\\(endhead|endfirsthead|endfoot|endlastfoot)\s*$\n?', '', t[k:e], flags=re.M)
        out.append('\\begin{center}\\small\n\\begin{tabular}{' + spec + '}' + body + '\\end{tabular}\n\\end{center}')
        i = e + len('\\end{longtable}')
    return ''.join(out)


t = unbreak_tables(t)

# Keep a run-in heading that introduces a table, the table, and its italic note on the same page.
_TAB = re.compile(r'(\\textbf\{[^{}\n]*\}\s*\n\n)?((?:\{\\def\\LTcaptype\{none\}[^\n]*\n)?)(\\begin\{center\}\\small\n\\begin\{tabular\}.*?\\end\{tabular\}\n\\end\{center\})(\s*\n\n\\emph\{[^\n]*\}[^\n]*\n)?', re.S)


def _keep(m):
    head = (m.group(1) or '').strip()
    note = (m.group(4) or '').strip()
    return (m.group(2) + '\\par\\noindent\\begin{minipage}{\\linewidth}\n' + (head + '\\par\n' if head else '') + m.group(3) +
            ('\n\\par\\vspace{0.3em}' + note + '\\par' if note else '') + '\n\\end{minipage}\\par\n')


t = _TAB.sub(_keep, t)

# Never leave a run-in heading or a proof label alone at the foot of a page.
t = re.sub(r'\n\n(\\textbf\{[^{}\n]*\}\s*\n\n)', r'\n\n\\Needspace{5\\baselineskip}\n\1', t)
t = re.sub(r'\n\n(\\textbf\{[^{}\n]*\}\s*\n\\begin\{(?:itemize|enumerate)\})', r'\n\n\\Needspace{5\\baselineskip}\n\1', t)
t = re.sub(r'\n\n(\\emph\{Proof\.\}\s*\n)', r'\n\n\\Needspace{5\\baselineskip}\n\1', t)

# References: hanging indent instead of bullets.
_r = t.find('\\section*{References}')
if _r >= 0:
    _a = t.find('\\begin{itemize}', _r); _b = t.find('\\end{itemize}', _a)
    seg = t[_a:_b + len('\\end{itemize}')]
    seg = seg.replace('\\begin{itemize}', '\\begin{list}{}{\\setlength{\\leftmargin}{1.5em}\\setlength{\\itemindent}{-1.5em}'
                      '\\setlength{\\itemsep}{2pt}\\setlength{\\parsep}{0pt}\\setlength{\\topsep}{0pt}}\\small', 1)
    seg = seg.replace('\\end{itemize}', '\\end{list}').replace('\\tightlist', '')
    t = t[:_a] + seg + t[_b + len('\\end{itemize}'):]
open(out, 'w', encoding='utf-8').write(t)
print('ok', len(t))
