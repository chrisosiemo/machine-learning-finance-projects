"""
chatbot

"""


# ======================================================================
# 1. Problem definition
# ======================================================================

# ======================================================================
# 2. Getting started—loading the libraries
# ======================================================================

# ======================================================================
# 2.1. Load libraries.
# ======================================================================
import spacy #Custom NER model.
from spacy.util import minibatch, compounding
from chatterbot import ChatBot
from chatterbot.logic import LogicAdapter
from chatterbot.trainers import ChatterBotCorpusTrainer
from chatterbot.trainers import ListTrainer
import random
from itertools import product

# ======================================================================
# 3. Training a default chatbot
# ======================================================================
chatB = ChatBot("Trader",
                preprocessors=['chatterbot.preprocessors.clean_whitespace'],
                logic_adapters=['chatterbot.logic.BestMatch',
                                'chatterbot.logic.MathematicalEvaluation'])
# Corpus Training
trainerCorpus = ChatterBotCorpusTrainer(chatB)
# Train based on English Corpus
trainerCorpus.train(
    "chatterbot.corpus.english"
)
# Train based on english greetings corpus
trainerCorpus.train("chatterbot.corpus.english.greetings")
# Train based on the english conversations corpus
trainerCorpus.train("chatterbot.corpus.english.conversations")
trainerConversation = ListTrainer(chatB)
# Train based on conversations
# List training
trainerConversation.train([
    'Help!',
    'Please go to google.com',
    'What is Bitcoin?',
    'It is a decentralized digital currency'
])
# You can train with a second list of data to add response variations
trainerConversation.train([
    'What is Bitcoin?',
    'Bitcoin is a cryptocurrency.'
])

# ======================================================================
# 4. Data preparation: Customized chatbot
# ======================================================================
companies = {
    'AAPL':  ['Apple', 'Apple Inc'],
    'BAC': ['BAML', 'BofA', 'Bank of America'],
    'C': ['Citi', 'Citibank'],
    'DAL': ['Delta', 'Delta Airlines']
}
ratios = {
    'return-on-equity-ttm': ['ROE', 'Return on Equity'],
    'cash-from-operations-quarterly': ['CFO', 'Cash Flow from Operations'],
    'pe-ratio-ttm': ['PE', 'Price to equity', 'pe ratio'],
    'revenue-ttm': ['Sales', 'Revenue'],
}
string_templates = ['Get me the {ratio} for {company}',
                   'What is the {ratio} for {company}?',
                   'Tell me the {ratio} for {company}',
                  ]

# ======================================================================
# 4.1. Data construction.
# ======================================================================
companies_rev = {}
for k, v in companies.items():
  for ve in v:
      companies_rev[ve] = k
  ratios_rev = {}
  for k, v in ratios.items():
        for ve in v:
             ratios_rev[ve] = k
  companies_list = list(companies_rev.keys())
  ratios_list = list(ratios_rev.keys())

# ======================================================================
# 4.2. Training data.
# ======================================================================
N_training_samples = 100
def get_training_sample(string_templates, ratios_list, companies_list):
    string_template = string_templates[random.randint(0, len(string_templates)-1)]
    ratio = ratios_list[random.randint(0, len(ratios_list)-1)]
    company = companies_list[random.randint(0, len(companies_list)-1)]
    sent = string_template.format(ratio=ratio, company=company)
    ents = {"entities": [(sent.index(ratio), sent.index(ratio)+len(ratio), 'RATIO'),
                         (sent.index(company), sent.index(company)+len(company), 'COMPANY')]}
    return (sent, ents)
TRAIN_DATA = [
get_training_sample(string_templates, ratios_list, companies_list) \
for i in range(N_training_samples)
]

# ======================================================================
# 5. Model creation and training.
# ======================================================================
nlp = spacy.blank("en")
ner = nlp.create_pipe("ner")
nlp.add_pipe(ner)
ner.add_label('RATIO')
ner.add_label('COMPANY')

# ======================================================================
# 5.1. Model optimization function
# ======================================================================
optimizer = nlp.begin_training()
move_names = list(ner.move_names)
pipe_exceptions = ["ner", "trf_wordpiecer", "trf_tok2vec"]
other_pipes = [pipe for pipe in nlp.pipe_names if pipe not in pipe_exceptions]
with nlp.disable_pipes(*other_pipes):  # only train NER
     sizes = compounding(1.0, 4.0, 1.001)
     # batch up the examples using spaCy's minibatch
     for itn in range(30):
        random.shuffle(TRAIN_DATA)
        batches = minibatch(TRAIN_DATA, size=sizes)
        losses = {}
        for batch in batches:
           texts, annotations = zip(*batch)
           nlp.update(texts, annotations, sgd=optimizer,
           drop=0.35, losses=losses)
        print("Losses", losses)

# ======================================================================
# 5.2. Custom logic adapter
# ======================================================================
from chatterbot.conversation import Statement
class FinancialRatioAdapter(LogicAdapter):
    def __init__(self, chatbot, **kwargs):
        super(FinancialRatioAdapter, self).__init__(chatbot, **kwargs)

    def process(self, statement, additional_response_selection_parameters=None):
        user_input = statement.text
        doc = nlp(user_input)
        company = None
        ratio = None
        confidence = 0
        # We need exactly 1 company and one ratio
        if len(doc.ents) == 2:
            for ent in doc.ents:
                if ent.label_ == "RATIO":
                    ratio = ent.text
                    if ratio in ratios_rev:
                        confidence += 0.5
                if ent.label_ == "COMPANY":
                    company = ent.text
                    if company in companies_rev:
                        confidence += 0.5
        if confidence > 0.99:  # it found a ratio and a company
            outtext = 'https://www.zacks.com/stock/chart/{company}/fundamental/{ratio}'.format(
                ratio=ratios_rev[ratio], company=companies_rev[company])
            confidence = 1
        else:
            outtext = 'Sorry! Could not figure out what the user wants'
            confidence = 0
        output_statement = Statement(text=outtext)
        output_statement.confidence = confidence
        return output_statement

# ======================================================================
# 5.3. Model usage—training and testing
# ======================================================================
from chatterbot import ChatBot
chatbot = ChatBot(
       "My ChatterBot",
       logic_adapters=[
        'financial_ratio_adapter.FinancialRatioAdapter'
    ]
)
converse()
