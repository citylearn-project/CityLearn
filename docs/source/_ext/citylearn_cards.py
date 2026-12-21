# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project
"""Link cards for the entry pages of the documentation.

Each line of the directive describes one card::

    .. citylearn-cards::
       :columns: 2
       :numbered:

       installation | Install CityLearn | One command, in a virtual environment.
       guides/feature_demand_response | Demand response | Requests to follow. | requests

The first field is a page of the site, with an optional section; the build
fails when that page does not exist. The optional last field names an icon in
``_static/icons``. With ``:numbered:``, ``:start:`` gives the first number, so
that the numbers run on across several groups of cards.
"""

import posixpath
from html import escape

from docutils import nodes
from docutils.parsers.rst import Directive, directives


class CityLearnCards(Directive):
    has_content = True
    option_spec = {
        'columns': lambda value: directives.choice(value, ('1', '2', '3')),
        'numbered': directives.flag,
        'start': directives.positive_int,
    }

    def run(self):
        env = self.state.document.settings.env
        here = posixpath.dirname(env.docname)
        cards = []
        number = self.options.get('start', 1) - 1

        for line in self.content:
            if not line.strip():
                continue

            fields = [field.strip() for field in line.split('|')]
            if len(fields) not in (3, 4):
                raise self.error(f'Expected "page | title | text | icon (optional)", got: {line}')

            target, title, text = fields[:3]
            page, _, anchor = target.partition('#')
            if page not in env.found_docs:
                raise self.error(f'Unknown page in a card: {page}')

            env.note_dependency(env.doc2path(page))
            link = posixpath.relpath(page + '.html', here or '.')
            if anchor:
                link += '#' + anchor

            number += 1
            lead = ''
            if 'numbered' in self.options:
                lead = f'<span class="citylearn-card-number">{number}</span>'
            elif len(fields) == 4:
                icon = posixpath.relpath(f'_static/icons/{fields[3]}.png', here or '.')
                lead = f'<img class="citylearn-card-icon" src="{escape(icon)}" alt="" width="56" height="56">'

            cards.append(
                f'<a class="citylearn-card" href="{escape(link)}">{lead}'
                f'<span class="citylearn-card-body"><strong>{escape(title)}</strong>'
                f'<span>{escape(text)}</span></span></a>'
            )

        columns = self.options.get('columns', '2')
        html = f'<div class="citylearn-cards citylearn-cards-{columns}">{"".join(cards)}</div>'
        return [nodes.raw('', html, format='html')]


def setup(app):
    app.add_directive('citylearn-cards', CityLearnCards)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
