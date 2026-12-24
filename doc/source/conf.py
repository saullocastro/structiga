# Configuration of Sphinx, see https://www.sphinx-doc.org/en/master/usage/configuration.html
import os
import sys

try:
    import structiga
except ImportError:                             # not installed: the extension built in place by jobs/dev_build.sh
    sys.path.insert(0, os.path.abspath('../../python'))
    import structiga

project = 'structiga'
author = 'Saullo G. P. Castro'
copyright = '2026, ' + author
version = release = structiga.__version__

extensions = ['sphinx.ext.autodoc', 'numpydoc', 'sphinx.ext.mathjax', 'myst_nb']
myst_enable_extensions = ['dollarmath', 'amsmath', 'deflist']
nb_execution_mode = 'off'                       # notebooks are stored with their outputs, see notebooks/run_all.py
default_role = 'math'
exclude_patterns = ['**.ipynb_checkpoints', '**/run_all.py']

autodoc_member_order = 'bysource'
numpydoc_class_members_toctree = False
numpydoc_show_class_members = False

html_theme = 'pydata_sphinx_theme'
html_title = 'structiga'
