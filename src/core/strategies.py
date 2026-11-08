"""Seven expression preferences sharing one concise, model-facing objective.

Only selected entries are rendered in the replacement prompt. Examples illustrate
transformations, not facts to copy or promises about tokenizer-specific savings.
"""
STYLE_NAMES = ("multilingual", "abbreviate", "share_structure", "relation_symbols",
               "logic_symbols", "numeric_notation", "emoji")

COMMON_COMPRESSION = (
    'Express the retained evidence in as few receiver tokens as possible for another '
    'capable language model. Remove filler, redundant wording and repeated facts. '
    'Complete sentences and human-readable prose are optional; telegraphic phrasing, '
    'mixed languages, conventional abbreviations, shared structure, explicit relation '
    'symbols, logical notation, digits and unambiguous emoji may be combined. '
    'Preserve recoverable meaning without a private codebook. The selected technique '
    'is the main emphasis, not an exclusive format: use it where it fits, allow '
    'compatible techniques to help, and never add notation merely to display a style.'
)

EXPRESSION_GUIDANCE = {
    # Fixed concise controls remain available to the diagnostic ladder only.
    # This key is not a selectable action in the primary seven-strategy policy.
    'concise': (
        'Shorten wording while keeping ordinary, explicit language. Remove filler, '
        'redundant grammatical scaffolding and repeated statements; replace a long '
        'phrase with a shorter equivalent. Preserve who did what to whom and every '
        'answer-relevant qualifier. Do not reduce an evidence sentence to a list of '
        'keywords or introduce private shorthand. If further shortening would make '
        'the relation ambiguous, keep the necessary words.'),
    'multilingual': (
        'Replace a common word or phrase with a shorter equivalent across languages. '
        'Preserve the complete meaning, including negation, certainty '
        'and grammatical role; switch only where the surrounding relation remains '
        'clear. Keep answer-bearing names, titles, source dates and identifying '
        'terms in their source spelling. Do not append a second-language gloss or '
        'repeat the same fact in two languages. If equivalence or token saving is '
        'unclear, keep the source wording.'),
    'abbreviate': (
        'Replace verbose common wording with a conventional abbreviation that the '
        'receiver can interpret without a new definition. Reuse short references '
        'only when their referent is unambiguous and its full anchor survives in '
        'the output context. Preserve source spelling of answer-bearing names, '
        'including places and organizations, titles, dates and identifying terms. '
        'Do not replace their only source-form occurrence with an abbreviation. '
        'Never invent initials, codes or a '
        'glossary to save space. Keep the full phrase when an abbreviation has '
        'multiple plausible meanings.'),
    'share_structure': (
        'Merge genuinely repeated evidence and share a repeated subject, predicate '
        'or condition across clauses. State each distinct fact once while keeping '
        'its entity, role, date and qualifiers attached to it. Share a condition '
        'only across the clauses it originally governs. Do not turn separate '
        'subject-object pairs into an ambiguous list, combine different events, '
        'or erase conflicting claims. When a shared reference would be unclear, '
        'repeat the necessary name or relation.'),
    'relation_symbols': (
        'Replace verbose relational phrasing with compact labelled links or fields. '
        'Keep the relation label, its direction and the identities of both endpoints '
        'explicit: founder, composer, author and location are different relations. '
        'Attach dates and qualifiers to the correct link. Use an arrow only with '
        'a clear label; adjacency alone must not imply causation, ownership or '
        'chronology. Keep ordinary relation words when notation would be longer '
        'or less clear.'),
    'logic_symbols': (
        'Use familiar logical operators with explicit grouping for conjunction, '
        'alternatives, negation or conditions. Preserve the exact scope and strength '
        'of each statement. Keep distinctions such as if versus only if, may versus '
        'must, and not both versus neither. Keep predicates and entity names '
        'readable; do not replace them with invented variables. If a formula could '
        'change the condition or require a legend, retain the original connective '
        'in concise words.'),
    'numeric_notation': (
        'Use compact digits and familiar notation for supporting quantities, units '
        'and bounds. If a quantity could answer the question, retain its source '
        'wording once instead of converting its only occurrence. Preserve exact '
        'values, signs, units, precision, approximation '
        'and inclusive or exclusive endpoints. Keep each quantity attached to '
        'the entity it measures. Preserve full source date spelling, including '
        'month names and years. Do not round, perform new arithmetic, convert '
        'units or replace a value with an inferred one. Keep words where a '
        'symbol would make the bound ambiguous.'),
    'emoji': (
        'Use a conventional emoji only when it replaces an explicit, familiar '
        'event or state with the same meaning in fewer receiver tokens. Preserve '
        'the subject and any condition, time or negation that the icon does not '
        'express. Never use icons for proper names, technical relations or evidence '
        'that requires an exact verbal distinction. Do not decorate the text, '
        'duplicate an icon with its verbal gloss, or invent a codebook. Otherwise '
        'keep concise words.'),
}

EXPRESSION_EXAMPLES = {
    'concise': (
        'Mira Chen is the person who founded Westmere Lab.',
        'Mira Chen founded Westmere Lab.'),
    'multilingual': (
        'Mira Chen is the older sister of Evan Chen.',
        'Mira Chen是Evan Chen的姐姐.'),
    'abbreviate': (
        'Mira Chen sent the memo as soon as possible.',
        'Mira Chen sent the memo ASAP.'),
    'share_structure': (
        'Mira Chen founded Westmere Lab in 1998. Mira Chen led Westmere Lab in 2000.',
        'Mira Chen founded Westmere Lab in 1998 and led it in 2000.'),
    'relation_symbols': (
        'Westmere Lab was founded by Mira Chen and is located in Lyon.',
        'Westmere Lab: founder=Mira Chen; location=Lyon.'),
    'logic_symbols': (
        'Entry is allowed only if a badge and an invitation are present.',
        'Entry allowed only if (badge AND invitation).'),
    'numeric_notation': (
        'The load must be at least five kilograms and less than eight kilograms.',
        'Load must be >=5 kg and <8 kg.'),
    'emoji': (
        'Smoking is prohibited in Westmere Lab.',
        'Westmere Lab: 🚭.'),
}


def expression_examples(actions):
    selected = actions or ('concise',)
    return ('Selected-action examples illustrate form only; never copy their facts. '
            'Use a transformation only where it fits the actual evidence and language '
            'preferences. These examples do not guarantee savings for every tokenizer.\n'
            +'\n'.join(f'{name} example:\nBefore: {EXPRESSION_EXAMPLES[name][0]}\n'
                       f'After: {EXPRESSION_EXAMPLES[name][1]}' for name in selected)+'\n')
