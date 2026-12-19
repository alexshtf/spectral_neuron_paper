"""Shared assertions for the figures returned by the plotting API."""


def legend_labels(fig) -> list[str]:
    return [text.get_text() for text in fig.legends[0].get_texts()]
