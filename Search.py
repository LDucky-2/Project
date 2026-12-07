import json
import re
import time
import unicodedata
import numpy
import pandas
import sklearn
import numpy as np
import joblib
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer

from Benchmark_queries import queries_data

# ==============================================================================
# CONFIGURATION & CONSTANTS
# ==============================================================================
CORPUS_PATH = "Earbuds_working_corpus.xlsx"
SHEET_NAME = "Earbuds_working_corpus"
RANDOM_SEED = 42
SVD_COMPONENTS = 100
E5_MODEL_NAME = "intfloat/multilingual-e5-base"

# SELECTIVE NORMALIZATION & FROZEN RULES
PROTECTED_ENGLISH = {
    'the', 'is', 'it', 'and', 'i', 'a', 'but', 'very', 'this', 'for', 'to', 'you', 'in', 'not',
    'was', 'best', 'use', 'all', 'so', 'great', 'with', 'of', 'can', 'as', 'fast', 'also',
    'overall', 'just', 'are', 'on', 'one', 'time', 'everything', 'well', 'ok', 'okay',
    'excellent', 'satisfied', 'received', 'perfect', 'my', 'that', 'like', 'amazing', 'after',
    'really', 'at', 'its', 'am', 'buy', 'have', 'much', 'too', 'original', 'got', 'me',
    'better', 'works', 'service', 'if', 'days', 'bad', 'using', 'working', 'from', 'awesome',
    'only', 'be', 'they', 'will', 'arrived', 'man', 'right', 'budget', 'long', 'problem',
    'range', 'side', 'average', 'no', 'money', 'same', 'used', 'than', 'hours', 'phone', 'up',
    'highly', 'happy', 'super', 'low', 'music', 'has', 'love', 'left', 'looks', 'app', 'work',
    'or', 'authentic', 'sounds', 'value', 'other', 'more', 'ear', 'life', 'premium', 'an',
    'bit', 'goods', 'within', 'clear', 'quickly', 'top', 'full', 'call', 'came', 'now', 'worth',
    'back', 'fine', 'black', 'don', 'even', 'experience', 'connect', 'month', 'noise', 'first',
    'out', 'any', 'light', 'last', 'fully', 'still', 'give', 'them', 'little', 'been', 'base',
    'then', 'type', 'condition', 'get', 'quick', 'there', 'which', 'design', 'colour', 'color',
    'over', 'item', 'months', 'hour', 'according', 'gaming', 'picture', 'big', 'volume', 'pretty',
    'when', 'off', 'what', 'enough', 'expected', 'think', 'mode', 'look', 'looking', 'bought',
    'size', 'day', 'quite', 'would', 'beautiful', 'ordered', 'issue', 'friendly', 'totally',
    'about', 'impressive', 'deal', 'by', 'how', 'high', 'shop', 'cancellation', 'without',
    'should', 'almost', 'free', 'response', 'though', 'cute', 'connection', 'both', 'everyone',
    'purchase', 'fake', 'intact', 'white', 'thing', 'discount', 'charged', 'two', 'before',
    'copy', 'see', 'because', 'wow', 'hope', 'late', 'loved', 'store', 'offer', 'notch', 'carry',
    'check', 'say', 'disappointed', 'comfortable', 'another', 'genuine', 'such', 'liked', 'some',
    'control', 'normal', 'perfectly', 'gift', 'properly', 'packed', 'calling', 'version',
    'wireless', 'gen', 'cool', 'voice', 'feel', 'performance', 'does', 'doesn', 'fit', 'decent',
    'power', 'under', 'purchased', 'brand', 'point', 'let', 'these', 'choice', 'had', 'far',
    'honest', 'around', 'expect', 'want', 'trusted', 'buying', 'touch', 'cost', 'again', 'poor',
    'extra', 'change', 'easy', 'didn', 'could', 'delivered', 'while', 'gives', 'show', 'display',
    'cover', 'your', 'week', 'haven', 'game', 'lasting', 'definitely', 'video', 'rating', 'year',
    'few', 'behaviour', 'actually', 'heavy', 'plus', 'need', 'who', 'pay', 'built', 'new', 'play',
    'wonderful', 'support', 'features', 'worst', 'pic', 'kind', 'try', 'blue', 'ever', 'cheap',
    'otherwise', 'gave', 'anyone', 'connectivity', 'provide', 'pocket', 'port', 'issues', 'took',
    'easily', 'total', 'minutes', 'always', 'sometimes', 'lasts', 'given', 'transparent', 'early',
    'description', 'know', 'hand', 'reviewing', 'people', 'estimated', 'turn', 'nice', 'good',
    'product', 'products', 'quality', 'sound', 'price', 'seller', 'sellar', 'thanks', 'thank',
    'tnx', 'recommended', 'recommend', 'order', 'review', 'packaging', 'box', 'case', 'casing',
    'charging', 'charger', 'charge', 'battery', 'backup', 'delivery', 'cable', 'wire', 'c',
    'micro', 'usb', 'fast', 'slow', 'short', 'playtime', 'standby', 'lightweight', 'material',
    # Earbuds Technical & Audio Terms
    'anc', 'enc', 'tws', 'bass', 'earbuds', 'earbud', 'buds', 'bud', 'airpods', 'airpod',
    'airbuds', 'pods', 'pod', 'headphone', 'headphones', 'headpone', 'earphone', 'earphones',
    'bluetooth', 'bt', 'mic', 'microphone', 'latency', 'air', 'pro', 'max', 'lite', 'mini',
    'ultra', 'turbo', 'gravity', 'ipx', 'ipx4', 'ipx5', 'led',
    # Brand & Platform Names
    'daraz', 'oraimo', 'baseus', 'apple', 'iphone', 'realme', 'xiaomi', 'redmi', 'samsung',
    'lenovo', 'oneplus', 'sony', 'jbl', 'boat', 'anker', 'soundcore', 'haylou', 'qcy', 'defy',
    'motion', 'view', 'kfg', 'joyroom', 'ugreen', 'huawei', 'oppo', 'vivo', 'nokia', 'dubai',
    'china', 'bangladesh'
}

BANGLISH_TO_BANGLA = {
    # Negations & Compound Verbs
    'na': 'না', 'nah': 'না', 'nai': 'নাই', 'nei': 'নেই', 'noy': 'নয়', 'noi': 'নয়', 'ni': 'নি', 'naa': 'না',
    'hocce': 'হচ্ছে', 'hocche': 'হচ্ছে', 'hoise': 'হয়েছে', 'hoyeche': 'হয়েছে', 'hoye': 'হয়ে', 'hoy': 'হয়',
    'hoi': 'হয়', 'hobe': 'হবে', 'holo': 'হলো', 'hoto': 'হত', 'uthttese': 'উঠতেছে', 'uthtese': 'উঠতেছে',
    'uthe': 'উঠে', 'thake': 'থাকে', 'thak': 'থাক', 'thakbe': 'থাকবে', 'chole': 'চলে', 'cholse': 'চলছে',
    'cholbe': 'চলবে', 'chilo': 'ছিল', 'cilo': 'ছিল', 'silo': 'ছিল', 'ase': 'আছে', 'ache': 'আছে', 'ace': 'আছে',
    'ashe': 'আসে', 'asse': 'আসছে', 'asbe': 'আসবে', 'jay': 'যায়', 'jai': 'যায়', 'jabe': 'যাবে', 'dey': 'দেয়',
    'dei': 'দেয়', 'dibe': 'দিবে', 'dise': 'দিয়েছে', 'diye': 'দিয়ে', 'dilam': 'দিলাম', 'dile': 'দিলে',
    'den': 'দেন', 'dite': 'দিতে',
    # Quality & Sentiment Adjectives
    'valo': 'ভালো', 'vlo': 'ভালো', 'bhalo': 'ভালো', 'balo': 'ভালো', 'vhalo': 'ভালো',
    'valoi': 'ভালোই', 'vloi': 'ভালোই', 'bhaloi': 'ভালোই', 'baje': 'বাজে', 'kharap': 'খারাপ', 'nosto': 'নষ্ট',
    'faltu': 'ফালতু', 'sundor': 'সুন্দর', 'osthir': 'অস্থির', 'joss': 'জোস', 'sei': 'সেই', 'motamoti': 'মোটামুটি',
    'motamuti': 'মোটামুটি', 'thik': 'ঠিক', 'tik': 'ঠিক', 'beshi': 'বেশি', 'besi': 'বেশি',
    'beshikkhon': 'বেশিক্ষণ', 'kom': 'কম', 'taratari': 'তাড়াতাড়ি', 'khob': 'খুব', 'khub': 'খুব',
    'khubi': 'খুবই', 'onek': 'অনেক', 'onk': 'অনেক', 'onak': 'অনেক', 'ekdom': 'একদম', 'akdom': 'একদম',
    'ektu': 'একটু', 'aktu': 'একটু', 'ato': 'এত', 'eto': 'এত', 'aro': 'আরো', 'boro': 'বড়', 'halka': 'হালকা',
    'mota': 'মোটা', 'khon': 'ক্ষণ', 'alhamdulillah': 'আলহামদুলিল্লাহ', 'allah': 'আল্লাহ', 'dhonnobad': 'ধন্যবাদ',
    # Domain & Complaint Nouns/Verbs
    'chrg': 'চার্জ', 'crg': 'চার্জ', 'dam': 'দাম', 'dame': 'দামে', 'taka': 'টাকা', 'tk': 'টাকা', 'kotha': 'কথা',
    'kan': 'কান', 'kane': 'কানে', 'byatha': 'ব্যথা', 'betha': 'ব্যথা', 'kaj': 'কাজ', 'kore': 'করে', 'kora': 'করা',
    'kori': 'করি', 'korar': 'করার', 'korsi': 'করেছি', 'korte': 'করতে', 'korlam': 'করলাম', 'korsilam': 'করেছিলাম',
    'korchi': 'করছি', 'korse': 'করেছে', 'nite': 'নিতে', 'niye': 'নিয়ে', 'nilam': 'নিলাম', 'paren': 'পারেন',
    'paisi': 'পাইছি', 'paici': 'পাইছি', 'paichi': 'পাইছি', 'paise': 'পাইছে', 'pailam': 'পাইলাম',
    'peyechi': 'পেয়েছি', 'peyeci': 'পেয়েছি', 'peye': 'পেয়ে', 'pelam': 'পেলাম', 'pai': 'পাই',
    'jinis': 'জিনিস', 'jinish': 'জিনিস', 'obosta': 'অবস্থা', 'obostha': 'অবস্থা', 'somoy': 'সময়',
    'tarikh': 'তারিখ', 'din': 'দিন', 'mash': 'মাস', 'sopta': 'সপ্তাহ', 'ghonta': 'ঘন্টা', 'khule': 'খুলে',
    'dekhe': 'দেখে', 'dekhi': 'দেখি', 'dekha': 'দেখা', 'dekhlam': 'দেখলাম', 'deksilam': 'দেখছিলাম',
    'deoar': 'দেওয়ার', 'beboharer': 'ব্যবহারের', 'bebohar': 'ব্যবহার', 'lage': 'লাগে', 'lagse': 'লাগছে',
    'bole': 'বলে', 'bolar': 'বলার', 'chaile': 'চাইলে', 'caile': 'চাইলে', 'asha': 'আশা', 'asa': 'আশা',
    'mone': 'মনে', 'loss': 'লস', 'vanga': 'ভাঙা', 'bhanga': 'ভাঙা', 'pathaise': 'পাঠাইছে',
    'pathaiche': 'পাঠাইছে', 'lagale': 'লাগালে',
    # Pronouns, Particles & Connectors
    'ami': 'আমি', 'amar': 'আমার', 'amr': 'আমার', 'amake': 'আমাকে', 'apnara': 'আপনারা',
    'vai': 'ভাই', 'bhai': 'ভাই', 'tara': 'তারা', 'tar': 'তার', 'oder': 'ওদের',
    'sob': 'সব', 'sobai': 'সবাই', 'keo': 'কেউ', 'kew': 'কেউ', 'kichu': 'কিছু', 'kisu': 'কিছু',
    'kono': 'কোনো', 'ekta': 'একটা', 'akta': 'একটা', 'ek': 'এক', 'ak': 'এক', 'arekta': 'আরেকটা',
    'onno': 'অন্য', 'eta': 'এটা', 'ata': 'এটা', 'eita': 'এইটা', 'aita': 'এইটা', 'jeta': 'যেটা',
    'ta': 'টা', 'ti': 'টি', 'gula': 'গুলো', 'er': 'এর', 'e': 'এ', 'o': 'ও', 'r': 'আর', 'ar': 'আর',
    'kintu': 'কিন্তু', 'tobe': 'তবে', 'tai': 'তাই', 'tao': 'তাও', 'je': 'যে', 'jemon': 'যেমন',
    'temon': 'তেমন', 'moto': 'মতো', 'onujai': 'অনুযায়ী', 'onujayi': 'অনুযায়ী', 'hisabe': 'হিসাবে',
    'sathe': 'সাথে', 'theke': 'থেকে', 'theka': 'থেকে', 'por': 'পর', 'pore': 'পরে', 'age': 'আগে',
    'modde': 'মধ্যে', 'kache': 'কাছে', 'porjonto': 'পর্যন্ত', 'majhe': 'মাঝে', 'akhon': 'এখন',
    'ekhon': 'এখন', 'abar': 'আবার', 'matro': 'মাত্র', 'jonno': 'জন্য', 'ki': 'কি', 'koto': 'কত',
    'kothai': 'কোথায়', 'kno': 'কেন', 'keno': 'কেন', 'ei': 'এই', 'ai': 'এই', 'te': 'তে', 'ke': 'কে',
    'jak': 'যাক', 'ba': 'বা'
}

def clean_text(text: str) -> str:
    '''
    Removes unwanted characters and normalizes text for further processing.
    - Assigns canonical Unicode representation to composed characters.
    - Removes zero-width characters.
    - Removes the copy paste template from daraz comments.
    - Lowercase all text.
    - Removes unwanted characters while preserving sentence structure(emojis, decorative symbols, etc.).
    - Removes extra whitespace codes(tabs, newlines, etc.).
    - Returns cleaned text.
    '''
    text = str(text)
    text = unicodedata.normalize('NFC', text)                                   
    text = re.sub(r'[\u200b-\u200d\ufeff]', '', text)                           
    text = re.sub(r'কপি করার নিয়ম\s*:.*$', '', text, flags=re.DOTALL)          
    text = text.lower()                                                         
    text = re.sub(r'[^\u0980-\u09FFa-z0-9\s\.,!\?\'"\-/+%&]', ' ', text)        
    text = re.sub(r'\s+', ' ', text).strip()                                    
    return text

def convert_banglish_to_bangla_token(token: str, BANGLISH_TO_BANGLA: dict, PROTECTED_ENGLISH: set) -> str:
    '''
    Converts a Banglish token to its Bangla equivalent based on the Banglish-to-Bangla dictionary.
    - If the token is not a pure english word, returns it.
    - If the token is in the BANGLISH_TO_BANGLA Dictionary mapping, returns the Bangla equivalent.
    - If the token is in the PROTECTED_ENGLISH set, returns it.
    - Otherwise, returns the token as is.
    '''
    if not re.fullmatch(r"[a-z]+", token):
        return token
    if token in BANGLISH_TO_BANGLA:
        return BANGLISH_TO_BANGLA[token]
    if token in PROTECTED_ENGLISH:
        return token
    return token

def convert_banglish_to_bangla_text(text: str, BANGLISH_TO_BANGLA: dict, PROTECTED_ENGLISH: set) -> str:
    """
    Cleans the text and converts Banglish tokens to Bangla using the provided mapping and protected English set.
    """
    cleaned_text = clean_text(text)
    tokens = re.split(r"(\b[a-z]+\b)", cleaned_text)

    Converted_tokens = []
    for token in tokens:
        if re.fullmatch(r"[a-z]+", token):
            Converted_tokens.append(
                convert_banglish_to_bangla_token(token, BANGLISH_TO_BANGLA, PROTECTED_ENGLISH)
            )
        else:
            Converted_tokens.append(token)

    result = unicodedata.normalize("NFC", "".join(Converted_tokens))
    return re.sub(r"\s+", " ", result).strip()


def TF_IDF_n_gram_matrix(texts: list[str], analyzer, ngram_range, show_results: bool = False):
    '''
    Generates a TF-IDF matrix for the given texts using the specified analyzer and n-gram range. Basically converts the text data into a numerical representation that captures the importance of words or character sequences in the corpus.
    '''
    if analyzer == "word":
        vectorizer = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=ngram_range,
            token_pattern=r"[\u0980-\u09FF]+|[a-z0-9]+"
        )
    else:
        vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range)
    matrix = vectorizer.fit_transform(texts)
    if show_results:
        print(f"Character n-gram TF-IDF matrix shape: {matrix.shape}")
        print(list(vectorizer.get_feature_names_out()))
        print(matrix)

    return matrix, vectorizer

def latent_semantic_analysis(word_matrix, n_components, random_state):
    '''
    Performs Latent Semantic Analysis (LSA) on the given word matrix using Truncated SVD.(Basically reduces the dimensionality of the TF-IDF matrix to capture latent semantic structures.)
    '''
    turncated_singular_value_decomposition = TruncatedSVD(n_components=n_components, random_state=random_state)
    latent_semantic_analysis_matrix = normalize(turncated_singular_value_decomposition.fit_transform(word_matrix))
    return latent_semantic_analysis_matrix, turncated_singular_value_decomposition


def search_reviews(Review_Dataframe, INDEX, e5_model, query: str, method, number_of_results, normalized: bool = True) -> pandas.DataFrame:
    """
    Search wireless earbuds reviews across 8 configurations.
    - method: 'word_TF-IDF', 'character_TF-IDF', 'latent_Semantic_Analysis', or 'multilingual_E5_small'
    - normalized: False -> unnormalized (cleaned_text), True -> normalized (converted_text)
    """
    maximum_number_of_results = len(Review_Dataframe)
    number_of_results = max(1, min(int(number_of_results), maximum_number_of_results))
    if normalized:
        condition = "normalized"
        processed_query = convert_banglish_to_bangla_text(query, BANGLISH_TO_BANGLA, PROTECTED_ENGLISH)
    else:
        condition = "unnormalized"
        processed_query = clean_text(query)

    vectorizer_and_matrix = INDEX[condition]
    search_start_time = time.perf_counter()

    if method == "word_TF-IDF":
        vectorized_query = vectorizer_and_matrix["word_vectorizer"].transform([processed_query])
        scores = cosine_similarity(vectorized_query, vectorizer_and_matrix["word_matrix"]).flatten()
    elif method == "character_TF-IDF":
        vectorized_query = vectorizer_and_matrix["character_vectorizer"].transform([processed_query])
        scores = cosine_similarity(vectorized_query, vectorizer_and_matrix["character_matrix"]).flatten()
    elif method == "latent_Semantic_Analysis":
        LSA_TruncatedSVD_query = normalize(vectorizer_and_matrix["turncated_singular_value_decomposition"].transform(vectorizer_and_matrix["word_vectorizer"].transform([processed_query])))
        scores = cosine_similarity(LSA_TruncatedSVD_query, vectorizer_and_matrix["latent_semantic_analysis_matrix"]).flatten()
    elif method == "multilingual_E5_small":
        E5_embedded_query = e5_model.encode([f"query: {processed_query}"], normalize_embeddings=True)
        scores = (E5_embedded_query @ vectorizer_and_matrix["multilingual_E5_small"].T).flatten()
    else:
        raise ValueError(f"Unsupported method '{method}'. Choose from: word_TF-IDF, character_TF-IDF, latent_Semantic_Analysis, multilingual_E5_small.")
    time_elapsed = time.perf_counter() - search_start_time

    search_query_results_index = numpy.argsort(scores)[::-1][:number_of_results]

    # Edge case: If max score is <= 0 (no lexical match found)
    if numpy.max(scores) <= 0:
        return pandas.DataFrame({
            "rank": [1],
            "review_id": ["N/A"],
            "source_type": ["N/A"],
            "rating": [None],
            "original_text": ["No match found"],
            "processed_text": ["No match found"],
            "score": [0.0],
            "elapsed_time": [round(time_elapsed, 6)]
        })

    search_query_results_index = numpy.argsort(scores)[::-1][:number_of_results]
    return pandas.DataFrame(
        {
        "rank": range(1, number_of_results + 1),
        "review_id": Review_Dataframe.iloc[search_query_results_index]["review_id"].values,
        "source_type": Review_Dataframe.iloc[search_query_results_index]["source_type"].values,
        "rating": Review_Dataframe.iloc[search_query_results_index]["rating"].values,
        "original_text": Review_Dataframe.iloc[search_query_results_index]["original_text"].values,
        "processed_text": Review_Dataframe.iloc[search_query_results_index]["converted_text" if normalized else "cleaned_text"].values,
        "score": numpy.round(scores[search_query_results_index], 6),
        "elapsed_time": round(time_elapsed, 6)
        }
    )



def query(INDEX, Review_Dataframe, e5_model, number_of_results: int = 10, is_Benchmark: bool = True):
    '''

    '''
    All_results = pandas.DataFrame()
    if is_Benchmark:
        queries_dataframe = pandas.DataFrame(queries_data)
        for row_index, query_row in queries_dataframe.iterrows():
            for method in ['word_TF-IDF', 'character_TF-IDF', 'latent_Semantic_Analysis', 'multilingual_E5_small']:
                for normalized_flag in [False, True]:
                    results = search_reviews(Review_Dataframe, INDEX, e5_model, query_row["query_text"], method=method, number_of_results = number_of_results, normalized=normalized_flag, )
                    results["intent_id"] = query_row["intent_id"]
                    results["query_id"] = query_row["query_id"]
                    results["lang"] = query_row["lang"]
                    results["method"] = method
                    results["text_condition"] = "normalized" if normalized_flag else "unnormalized"
                    All_results = pandas.concat([All_results, results], ignore_index=True)
                    print(f"All queries found with {method} for query : {query_row["query_text"]}")
                    # print(results)
                    # print()
                    # print()
                    # print()
        reordered_columns = [
            "intent_id", "query_id", "lang", "method", "text_condition",
            "rank", "review_id", "score", "rating", "source_type",
            "original_text", "processed_text", "elapsed_time"
        ]
        All_results = All_results[reordered_columns]
    else:
        query = input("Query = ")
        for method in ['word_TF-IDF', 'character_TF-IDF', 'latent_Semantic_Analysis', 'multilingual_E5_small']:
            for normalized_flag in [False, True]:
                results = search_reviews(Review_Dataframe, INDEX, e5_model, query, method=method, number_of_results = number_of_results, normalized=normalized_flag)
                results["method"] = method
                results["text_condition"] = "normalized" if normalized_flag else "unnormalized"
                All_results = pandas.concat([All_results, results], ignore_index=True)
                print(f"All queries found with {method} for query : {query}")
                # print(results)
                # print()
                # print()
                # print()
    All_results.to_excel("Query_results.xlsx", sheet_name="Query_results", index=False)



def main():

    #############################
    '''
    MUST READ
    if you do have the files
    - Earbuds_converted_and_cleaned.xlsx
    - retrieval_index.joblib

    Run the dammn thing first

    if you do have the files then comment out the part ive mentioned to comment out
    '''
    #############################

    ##############################################################################################################################################################################
    '''Comment out'''

    Review_Dataframe = pandas.read_excel(CORPUS_PATH, sheet_name=SHEET_NAME)
    if len(Review_Dataframe) != 3990:
        print(f"Expected 3990 rows, found {len(Review_Dataframe)}")
        
    if Review_Dataframe["review_id"].nunique() != 3990:
        print("Duplicate review_id values found")
        
    if Review_Dataframe["review_text"].isna().sum() != 0:
        print("Null review_text values found")

    # Keep original review text untouched for display
    Review_Dataframe["original_text"] = Review_Dataframe["review_text"]

    Review_Dataframe["cleaned_text"] = Review_Dataframe["original_text"].apply(clean_text)
    Review_Dataframe["converted_text"] = Review_Dataframe["original_text"].apply(lambda x: convert_banglish_to_bangla_text(x, BANGLISH_TO_BANGLA, PROTECTED_ENGLISH))

    Review_Dataframe.to_excel("Earbuds_converted_and_cleaned.xlsx", sheet_name="Earbuds_converted_and_cleaned", index=False)
    ##############################################################################################################################################################################
    Review_Dataframe = pandas.read_excel("Earbuds_converted_and_cleaned.xlsx", sheet_name="Earbuds_converted_and_cleaned")

    e5_model = SentenceTransformer("./local_e5_model")
    INDEX = {}

    ##############################################################################################################################################################################
    '''Comment out'''

    for condition, column in [("unnormalized", "cleaned_text"), ("normalized", "converted_text")]:
        column_text = Review_Dataframe[column].fillna("").tolist()

        # Creating Word n-gram TF-IDF matrix for the selected column of text data
        word_matrix, word_vectorizer = TF_IDF_n_gram_matrix(
            column_text, analyzer="word", ngram_range=(1, 2), show_results=False
        )

        # Creating Character n-gram TF-IDF matrix for the same column of text data
        character_matrix, character_vectorizer = TF_IDF_n_gram_matrix(
            column_text, analyzer="char_wb", ngram_range=(3, 5), show_results=False
        )

        # Performing Latent Semantic Analysis (LSA) on the word matrix to reduce dimensionality and capture latent semantic structures
        latent_semantic_analysis_matrix, turncated_singular_value_decomposition = latent_semantic_analysis(
            word_matrix, n_components=SVD_COMPONENTS, random_state=RANDOM_SEED
        )

        # The E5 model is a multilingual sentence embedding model that can encode text into dense vector representations. 
        # It is designed to capture semantic meaning across multiple languages, making it suitable for cross-lingual tasks. 
        # In this code, we are using the E5 model to generate embeddings for the text data in the specified column (either "cleaned_text" or "converted_text") of the Review_Dataframe.
        # The embeddings are normalized and saved as a NumPy array for later use in retrieval tasks.
        multilingual_E5_base_embeddings = e5_model.encode(
            [f"passage: {text}" for text in column_text],
            normalize_embeddings=True,
            show_progress_bar=True
        )

        INDEX[condition] = {
            "word_vectorizer": word_vectorizer,
            "word_matrix": word_matrix,
            "character_vectorizer": character_vectorizer,
            "character_matrix": character_matrix,
            "turncated_singular_value_decomposition": turncated_singular_value_decomposition,
            "latent_semantic_analysis_matrix": latent_semantic_analysis_matrix,
            "multilingual_E5_base": multilingual_E5_base_embeddings,
        }

    # Save the entire INDEX dictionary (all 4 methods × 2 conditions) to a single file
    joblib.dump(INDEX, "retrieval_index.joblib", compress=3)
    ##############################################################################################################################################################################

    # loads the INDEX dictionary
    INDEX = joblib.load("retrieval_index.joblib")
    Flag = True
    print("This allows search in 3 types : English, Banglish, Bengali")
    print("should return the search results")
    print("you can search either by writing a query yourself, or by using a premade Benchmark query")
    while Flag:
        is_manual = input("y = if you want to search yourself, n = if you want to use premade benchmark query : ")
        number_of_results = int(input("Number of results you want to see = "))

        if is_manual == "y":
            query(INDEX, Review_Dataframe, e5_model, number_of_results, False)
        else:
            query(INDEX, Review_Dataframe, e5_model, number_of_results)
        repeat = input("Want to search again(y/n) = ")
        if repeat == "n":
            Flag = False

main()