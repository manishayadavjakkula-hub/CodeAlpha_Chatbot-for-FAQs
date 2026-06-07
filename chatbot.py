import nltk
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# FAQ Data
faqs = {
    "What is your return policy?": "You can return the product within 7 days.",
    "How long does delivery take?": "Delivery usually takes 3-5 business days.",
    "Do you offer cash on delivery?": "Yes, cash on delivery is available.",
    "How can I track my order?": "You can track your order using tracking link."
}

questions = list(faqs.keys())
answers = list(faqs.values())

stop_words = set(stopwords.words('english'))

# Preprocessing function
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    
    return " ".join(tokens)

processed_questions = [preprocess(q) for q in questions]

# Chatbot function
def chatbot(user_input):
    
    user_input_processed = preprocess(user_input)
    
    all_questions = processed_questions + [user_input_processed]
    
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(all_questions)
    
    similarity = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])
    
    index = similarity.argmax()
    
    return answers[index]

# Chat loop
print("FAQ Chatbot (Type 'exit' to stop)")

while True:
    user_input = input("You: ")
    
    if user_input.lower() == "exit":
        print("Chatbot: Thank you!")
        break
        
    print("Chatbot:", chatbot(user_input))