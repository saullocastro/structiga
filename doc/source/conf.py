# Configuration of Sphinx, see https://www.sphinx-doc.org/en/master/usage/configuration.html
import os
import sys

try:
    import structiga
except ImportError:                             # not installed: the extension built in place by jobs/dev_build.sh
    sys.path.insert(0, os.path.abspath('../../python'))
    import structiga

project = 'structiga'
author = 'Claude, Saullo G. P. Castro'
copyright = '2026, Saullo G. P. Castro'
version = release = structiga.__version__

extensions = ['sphinx.ext.autodoc', 'numpydoc', 'sphinx.ext.mathjax', 'myst_nb']
myst_enable_extensions = ['dollarmath', 'amsmath', 'deflist']
nb_execution_mode = 'off'                       # notebooks are stored with their outputs, see notebooks/run_all.py
default_role = 'math'
nitpicky = True                                 # a link to a name that is not in the API is a warning; the types of parameters are words, not links
nitpick_ignore_regex = [('py:class', '.*')]
exclude_patterns = ['**.ipynb_checkpoints', '**/run_all.py']

autodoc_member_order = 'bysource'
numpydoc_class_members_toctree = False
numpydoc_show_class_members = False

html_theme = 'pydata_sphinx_theme'
html_extra_path = ['llms.txt']

# Every release and the branch master have their own pages, see doc/deploy.py. The workflow says which ones are built.
doc_version = os.environ.get('DOC_VERSION', 'main')
if doc_version == 'main':
    release = 'dev'                             # shows a note with a link to the latest release
    version = release
html_title = 'structiga ' + doc_version
html_theme_options = {
    'switcher': {'json_url': 'https://saullocastro.github.io/structiga/versions.json', 'version_match': doc_version},
    'check_switcher': False,                    # the building of pages must not depend on the site
    'navbar_end': ['version-switcher', 'theme-switcher', 'navbar-icon-links'],
    'show_version_warning_banner': True,
}
