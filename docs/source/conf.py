# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / '_ext'))
from citylearn.__init__ import __version__


# -- Project information -----------------------------------------------------

project = 'CityLearn'
copyright = 'CityLearn a Series of LF Projects, LLC'
author = 'Contributors to the CityLearn Project'

# The full version, including alpha/beta/rc tags
release = __version__


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    'citylearn_guides',
    'citylearn_cards',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.autodoc',
    'sphinxcontrib.bibtex', # for citations
    'sphinxemoji.sphinxemoji', # for emojis
    'sphinx_copybutton', # to copy code block
    'myst_nb', # jupyter notebook
    'nbsphinx_link', # link jupyter notebook from dir that is not in docs/
    'sphinx_panels', # for backgrounds
    'sphinxarg.ext', # document CLI
]

# source for bib references
bibtex_bibfiles = ['references.bib']

# citation style
bibtex_default_style = 'plain'
bibtex_reference_style = 'label'

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['guides/retired_datasets.md']

# Canonical Markdown guides are published by citylearn_guides at build time.
myst_heading_anchors = 4
nb_execution_mode = 'off'
nbsphinx_execute = 'never'


# Keep "--" as typed: command options such as --stop-output must not turn into dashes.
smartquotes_action = 'qe'

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'sphinx_rtd_theme'

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']
html_extra_path = ['llms.txt']
html_css_files = ['citylearn.css']

# The official CityLearn logo, from the LF Energy artwork repository
# (https://github.com/lf-energy/artwork/tree/main/projects/citylearn).
html_logo = '../../assets/images/citylearn-logo.svg'
# The menu shows the eight sections; each one opens to show its pages.
html_theme_options = {
    'logo_only': True,
    'style_nav_header_background': '#ffffff',
    'collapse_navigation': False,
    'navigation_depth': 4,
}

#html context
html_context = {
  'display_github': True,
  'github_user': 'citylearn-project',
  'github_repo': 'CityLearn',
  'github_version': 'master/docs/source/',
}


# -- Link check (sphinx-build -b linkcheck, run weekly by docs-linkcheck.yml) --

# Sites that refuse automated requests but work in a browser.
linkcheck_ignore = [
    r'https://www\.ercot\.com/.*',
    r'https://www\.sciencedirect\.com/.*',
    r'https://eta\.lbl\.gov/.*',
    # A DOI leads to the publisher, and these publishers refuse the request: E3S
    # Web of Conferences, Taylor & Francis, ACM, SAGE, ResearchGate and the Texas
    # Data Repository, in the order of the prefixes.
    r'https://doi\.org/10\.(1051|1080|1145|1177|13140|18738)/.*',
    r'https://dl\.acm\.org/.*',
    # The images exist only in the HTML build, where check_docs.py checks them.
    r'(\.\./)?_images/.*',
]
linkcheck_timeout = 30
linkcheck_retries = 2
# GitHub renders heading anchors with JavaScript, so they cannot be checked.
linkcheck_anchors_ignore_for_url = [r'https://github\.com/.*']


_REEXPORT_PACKAGE_DOCS = {
    'api/citylearn': 'citylearn',
    'api/citylearn.agents': 'citylearn.agents',
    'api/citylearn.mobility': 'citylearn.mobility',
}


def _skip_package_reexports(app, what, name, obj, skip, options):
    # Top-level package __init__ modules lazily re-export public symbols from their canonical
    # submodules. Skipping those re-exports on the package index pages keeps each symbol's
    # canonical module page unambiguous for cross-references and viewcode backlinks.
    package = _REEXPORT_PACKAGE_DOCS.get(getattr(getattr(app, 'env', None), 'docname', None))
    if package is not None:
        obj_module = getattr(obj, '__module__', None)
        if obj_module is not None and obj_module != package:
            return True
    return skip


def setup(app):
    app.connect('autodoc-skip-member', _skip_package_reexports)
