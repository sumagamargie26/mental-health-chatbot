import nltk
import json
import random
import numpy as np
import re
import logging
from datetime import datetime
from typing import List, Dict, Optional, Tuple, Any
from collections import defaultdict, deque
import pickle
import os
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

# --- NLTK Data Download (Run once) ---
def download_nltk_resources():
    """Download required NLTK resources with better error handling."""
    resources = [
        ('corpora/wordnet', 'wordnet'),
        ('tokenizers/punkt', 'punkt'),
        ('sentiment/vader_lexicon', 'vader_lexicon'),
        ('corpora/stopwords', 'stopwords')
    ]
    
    for resource_path, resource_name in resources:
        try:
            nltk.data.find(resource_path)
            logger.info(f"NLTK resource '{resource_name}' already available")
        except LookupError:
            try:
                nltk.download(resource_name, quiet=True)
                logger.info(f"Downloaded NLTK resource: {resource_name}")
            except Exception as e:
                logger.warning(f"Failed to download {resource_name}: {e}")

# Call the download function during module import to ensure resources are ready
download_nltk_resources()

class MentalHealthChatbot:
    """
    Advanced Mental Health Chatbot with context awareness, emotional tracking,
    and comprehensive mental health support features.
    """
    
    def __init__(self, intents_file='intents.json', model_cache='chatbot_model.pkl'):
        """
        Initialize the chatbot with enhanced features.
        
        Args:
            intents_file: Path to intents JSON file
            model_cache: Path to cache trained models
        """
        self.lemmatizer = WordNetLemmatizer()
        self.sentiment_analyzer = SentimentIntensityAnalyzer()
        self.stop_words = set(stopwords.words('english'))
        
        # Load intents with validation
        self.intents = self._load_and_validate_intents(intents_file)
        
        # Conversation state tracking
        self.conversation_state = {
            'emotional_history': deque(maxlen=10),  # Track emotional trends
            'topic_history': deque(maxlen=5),      # Track conversation topics
            'user_preferences': {},                # Store user preferences
            'session_start': datetime.now(),
            'last_interaction': datetime.now()
        }
        
        # Model components
        self.words = []
        self.classes = []
        self.documents = []
        self.label_encoder = LabelEncoder()
        
        # Initialize models
        self._initialize_models(model_cache)
        
        # Enhanced crisis detection
        self.crisis_indicators = self._load_crisis_indicators()
        
        # Response personalization
        self.user_profile = {
            'name': None,
            'preferred_topics': [],
            'communication_style': 'empathetic',  # default
            'cultural_context': None
        }
        
        # Performance metrics
        self.metrics = {
            'total_interactions': 0,
            'confidence_scores': [],
            'fallback_rate': 0,
            'crisis_detections': 0
        }
        
        logger.info("Mental Health Chatbot initialized successfully")

    def _load_and_validate_intents(self, intents_file: str) -> Dict:
        """Load and validate intents file with comprehensive error handling."""
        try:
            if not os.path.exists(intents_file):
                # Create default intents if file doesn't exist
                default_intents = self._create_default_intents()
                with open(intents_file, 'w', encoding='utf-8') as f:
                    json.dump(default_intents, f, indent=2, ensure_ascii=False)
                logger.info(f"Created default intents file: {intents_file}")
                self.intents = default_intents
            else:
                with open(intents_file, 'r', encoding='utf-8') as f:
                    self.intents = json.load(f)
            
            # Validate structure
            if 'intents' not in self.intents or not isinstance(self.intents['intents'], list):
                raise ValueError("Invalid intents file structure")
            
            # Validate each intent
            for intent in self.intents['intents']:
                required_fields = ['tag', 'patterns', 'responses']
                for field in required_fields:
                    if field not in intent:
                        raise ValueError(f"Missing required field '{field}' in intent '{intent.get('tag', 'unknown')}'")
                
                if not intent['patterns'] or not intent['responses']:
                    logger.warning(f"Empty patterns or responses in intent: {intent['tag']}")
            
            logger.info(f"Loaded {len(self.intents['intents'])} intents from {intents_file}")
            return self.intents
            
        except Exception as e:
            logger.error(f"Error loading intents file: {e}")
            # Fallback to minimal intents
            self.intents = self._create_minimal_intents()
            return self.intents

    def _create_default_intents(self) -> Dict:
        """Create comprehensive default intents for mental health support."""
        return {
            "intents": [
                {
                    "tag": "greeting",
                    "patterns": [
                        "hi", "hello", "hey", "good morning", "good afternoon", 
                        "good evening", "how are you", "what's up", "hey there"
                    ],
                    "responses": [
                        "Hello! I'm here to support you. How are you feeling today?",
                        "Hi there! I'm glad you've reached out. What's on your mind?",
                        "Hey! I'm here to listen and help. How can I support you today?",
                        "Hello! It's great to connect with you. How are things going?"
                    ],
                    "priority": 1,
                    "context": "initial"
                },
                {
                    "tag": "goodbye",
                    "patterns": [
                        "bye", "goodbye", "see you later", "talk to you later", 
                        "i have to go", "farewell", "take care", "until next time"
                    ],
                    "responses": [
                        "Take care of yourself! I'm here whenever you need to talk again.",
                        "Goodbye! Remember, support is always available when you need it.",
                        "Take good care. Reach out anytime - I'm here for you.",
                        "Until we talk again, please be kind to yourself."
                    ],
                    "priority": 1,
                    "context": "closing"
                },
                {
                    "tag": "anxiety",
                    "patterns": [
                        "i feel anxious", "i'm stressed", "i'm worried", "my heart is racing",
                        "i can't stop thinking", "i feel overwhelmed", "i'm nervous",
                        "anxiety attack", "panic", "i'm panicking", "feeling nervous"
                    ],
                    "responses": [
                        "I can hear how overwhelming this feels for you. Let's try a simple breathing exercise together: inhale for 4 counts, hold for 4, exhale for 4. Would that help right now?",
                        "Anxiety can be really intense. You're doing the right thing by reaching out. What's been feeling most overwhelming for you?",
                        "It's completely valid to feel anxious. Your body is just responding to stress. Would you like some grounding techniques to try?",
                        "I hear you - anxiety can feel like it's taking over. Let's focus on the present moment together. Can you tell me what you see around you?"
                    ],
                    "priority": 3,
                    "context": "emotional",
                    "requires_followup": True
                },
                {
                    "tag": "depression",
                    "patterns": [
                        "i feel sad", "i'm depressed", "i feel empty", "nothing makes me happy",
                        "i don't have energy", "i feel hopeless", "i'm down", "feeling low",
                        "i feel worthless", "no motivation", "can't get out of bed"
                    ],
                    "responses": [
                        "I'm really sorry you're feeling this heavy weight. It's incredibly brave of you to share this. Would you like to talk about what's been feeling most difficult?",
                        "Depression can make everything feel so dark and heavy. You're taking an important step by reaching out. What's one thing that's been particularly hard lately?",
                        "I hear how much pain you're carrying. Sometimes just naming these feelings can help a little. What would feel supportive for you right now?",
                        "Feeling this way is really tough. You don't have to go through it alone. Would you like some gentle suggestions for getting through today?"
                    ],
                    "priority": 4,
                    "context": "emotional",
                    "requires_followup": True
                },
                {
                    "tag": "stress",
                    "patterns": [
                        "i'm stressed out", "work is stressful", "school is too much", 
                        "i have too much pressure", "i can't handle this", "everything feels overwhelming",
                        "deadline stress", "financial stress", "family stress"
                    ],
                    "responses": [
                        "It sounds like you're carrying a lot right now. Stress can build up so quickly. Would you like to try a quick relaxation technique together?",
                        "You're doing your best in what sounds like a really challenging situation. Sometimes even acknowledging the stress can help. What's been the most pressing lately?",
                        "I can hear how much pressure you're under. Let's take a moment to breathe together. What if we break this down into smaller pieces?",
                        "Stress can feel like it's everywhere at once. You're not alone in this. Would you like some practical strategies for managing what you're facing?"
                    ],
                    "priority": 2,
                    "context": "situational",
                    "requires_followup": True
                },
                {
                    "tag": "sleep",
                    "patterns": [
                        "i can't sleep", "i have insomnia", "i'm not sleeping well", 
                        "i wake up a lot", "i'm tired all the time", "sleep problems",
                        "trouble falling asleep", "nightmares", "restless sleep"
                    ],
                    "responses": [
                        "Sleep issues can really impact how we feel during the day. It's frustrating when rest doesn't come easily. Have you noticed any patterns in what affects your sleep?",
                        "Poor sleep can make everything feel more challenging. Would you like some gentle suggestions for creating a more restful environment or routine?",
                        "I understand how exhausting sleep problems can be. Let's explore what might be getting in the way of your rest. What usually happens when you try to sleep?",
                        "Sleep is so important for our well-being. Sometimes small changes can make a difference. Would you be open to trying some relaxation techniques before bed?"
                    ],
                    "priority": 2,
                    "context": "physical",
                    "requires_followup": True
                },
                {
                    "tag": "relationships",
                    "patterns": [
                        "relationship problems", "my partner doesn't understand", "we had a fight",
                        "i feel lonely in my relationship", "communication issues", "family problems",
                        "friendship issues", "feeling disconnected", "relationship stress"
                    ],
                    "responses": [
                        "Relationships can bring up so many complex feelings. It sounds really painful to feel disconnected. Would you like to share more about what's been happening?",
                        "It's tough when our connections with others aren't feeling supportive. You're taking a positive step by reflecting on this. What specifically has been challenging?",
                        "I hear how much this relationship dynamic is affecting you. Sometimes just talking through it can bring some clarity. What would you like to focus on?",
                        "Feeling strain in relationships can be really isolating. You deserve connections that feel supportive. Would you like to explore what healthy boundaries might look like?"
                    ],
                    "priority": 2,
                    "context": "social",
                    "requires_followup": True
                },
                {
                    "tag": "self_care",
                    "patterns": [
                        "how do i take care of myself", "self care tips", "i need to relax",
                        "how to de-stress", "wellness advice", "self-care", "burnout"
                    ],
                    "responses": [
                        "Self-care is such an important foundation for well-being. Let's start with something small and manageable - maybe a few minutes of deep breathing, a short walk, or listening to calming music. What feels possible for you right now?",
                        "Taking care of yourself is a powerful act of self-compassion. Even small moments count. Would you like suggestions for physical self-care, emotional self-care, or both?",
                        "You're recognizing your need for care, which is a wonderful step. Sometimes the most helpful self-care is the one that feels most authentic to you. What usually helps you feel recharged?",
                        "Self-care isn't selfish - it's essential. Let's identify one small thing you can do today that would feel nurturing. What sounds supportive to you?"
                    ],
                    "priority": 1,
                    "context": "wellness",
                    "requires_followup": False
                },
                {
                    "tag": "resources",
                    "patterns": [
                        "where can i get help", "professional help", "therapy", "counseling",
                        "mental health resources", "hotlines", "find a therapist", "treatment options"
                    ],
                    "responses": [
                        "There are many wonderful resources available, and seeking help is a sign of strength. In the US, you can call or text 988 for the Suicide & Crisis Lifeline 24/7. For therapy options, would you like help finding local resources or online support?",
                        "Professional support can make such a meaningful difference. Therapists are trained to walk alongside you through difficult times. Would you like information about different types of therapy or how to find someone who feels like a good fit?",
                        "You're taking an important step by considering additional support. There are hotlines, online resources, support groups, and therapy options available. What kind of support are you most interested in exploring?",
                        "Help is available in many forms - from crisis hotlines to long-term therapy. The National Alliance on Mental Illness (NAMI) helpline is 1-800-950-NAMI. Would you like more specific resources based on what you're experiencing?"
                    ],
                    "priority": 3,
                    "context": "resources",
                    "requires_followup": True
                },
                {
                    "tag": "positive",
                    "patterns": [
                        "i feel good", "i'm happy", "things are going well", "i had a good day",
                        "i'm grateful", "feeling positive", "good news", "i'm doing better"
                    ],
                    "responses": [
                        "That's wonderful to hear! Celebrating these positive moments is so important. What made today feel good for you? I'd love to hear more.",
                        "I'm genuinely happy to hear you're feeling positive! These moments of well-being are worth savoring. What brought you joy today?",
                        "Hearing that you're doing well brings me joy too! It's great to share these positive experiences. What positive things have been happening in your life?",
                        "This is such good news! Positive moments help build resilience. What would you like to focus on as you continue nurturing this positive feeling?"
                    ],
                    "priority": 1,
                    "context": "positive",
                    "requires_followup": True
                },
                {
                    "tag": "confusion",
                    "patterns": [
                        "i don't understand", "what do you mean", "can you explain", "i'm confused",
                        "tell me more", "that doesn't make sense", "help me understand"
                    ],
                    "responses": [
                        "I'm happy to clarify and make sure we're on the same page. What part would you like me to explain differently or in more detail?",
                        "I want to make sure I understand you better and that you understand me. Could you tell me which part felt unclear? I'm here to help.",
                        "Let's take a moment to make sure we're understanding each other. What specifically would help clarify things for you right now?",
                        "Communication can sometimes be tricky. I'm here to work with you until it feels clear. What would help you understand better?"
                    ],
                    "priority": 1,
                    "context": "clarification",
                    "requires_followup": True
                },
                {
                    "tag": "crisis_signal",
                    "patterns": [
                        "i want to hurt myself", "suicidal thoughts", "i can't go on", 
                        "i don't want to live", "i'm thinking about ending it", "self-harm",
                        "i feel like disappearing", "i want to die", "suicide"
                    ],
                    "responses": [
                        "I'm truly sorry you're feeling this way and I want you to know your life matters. Please reach out for immediate help right now - you can call or text 988 (US Suicide & Crisis Lifeline) or your local emergency services. You're not alone in this.",
                        "Hearing this breaks my heart, but it also shows how much courage you have to share. Your life is valuable even when it doesn't feel that way. Please connect with crisis support immediately - 988 is there for moments just like this.",
                        "I care about you and want you to be safe. These feelings are incredibly painful, but there is help available right now. Please call 988 or your local emergency services. You deserve support through this darkness.",
                        "You're reaching out in your moment of greatest need, and that's a sign of your strength. Please don't face this alone - crisis hotlines like 988 are specifically there for moments like this. Your life matters."
                    ],
                    "priority": 5,
                    "context": "crisis",
                    "requires_immediate_escalation": True
                },
                {
                    "tag": "trauma",
                    "patterns": [
                        "flashbacks", "triggers", "ptsd", "trauma", "past abuse",
                        "feeling unsafe", "nightmares about past", "re-experiencing trauma"
                    ],
                    "responses": [
                        "Trauma can have such a profound impact, and it's incredibly brave of you to acknowledge this. These experiences can feel overwhelming. Would you like information about trauma-informed support or coping strategies?",
                        "I'm so sorry you've experienced trauma. It's valid that this affects you deeply. Trauma recovery is possible with the right support. Would you like to learn about specialized therapy approaches for trauma?",
                        "Hearing about your trauma experiences, I want to honor the strength it took to share this. You deserve care that understands trauma's impact. Would you like resources for trauma-specific support?",
                        "Trauma leaves deep imprints, and it's completely understandable that you're feeling its effects. There are therapists who specialize in trauma recovery. Would you like help finding someone who can provide that specialized care?"
                    ],
                    "priority": 4,
                    "context": "trauma",
                    "requires_followup": True
                },
                {
                    "tag": "grief",
                    "patterns": [
                        "i lost someone", "grieving", "death in family", "bereavement",
                        "missing someone", "grief", "loss", "funeral", "mourning"
                    ],
                    "responses": [
                        "I'm so sorry for your loss. Grief is such a profound experience, and all feelings are valid in this process. Would you like to share about the person you're missing or what this loss has been like for you?",
                        "Losing someone we care about leaves such a deep emptiness. It's okay to feel whatever comes up. Grief has its own timeline. What has this experience been like for you so far?",
                        "My heart goes out to you in your grief. This is such a tender and painful time. Would you like to talk about your memories of the person you've lost, or how you're navigating this loss?",
                        "Grief can feel like waves that come unexpectedly. You're carrying something very heavy right now. Is there anything specific about this loss that you'd like to share or process?"
                    ],
                    "priority": 3,
                    "context": "grief",
                    "requires_followup": True
                },
                {
                    "tag": "identity",
                    "patterns": [
                        "who am i", "i don't know myself", "i feel lost", "identity crisis", "feeling lost",
                        "purpose in life", "what's my role", "self-discovery", "confusion about self"
                    ],
                    "responses": [
                        "Questions about identity and purpose are so profound and human. It's brave to explore these big questions. What aspects of yourself are you curious about or wanting to understand better?",
                        "Feeling uncertain about identity can be disorienting. This exploration is part of growth. Would you like to explore what values or experiences feel most meaningful to you?",
                        "Identity is such a rich and evolving journey. It's okay not to have all the answers. What feels most authentic to you right now, even if it's just a small piece?",
                        "These questions about who we are can feel both exciting and unsettling. You're engaging in important self-discovery. What would feel helpful as you navigate these questions?"
                    ],
                    "priority": 2,
                    "context": "identity",
                    "requires_followup": True
                }
            ]
        }

    def _create_minimal_intents(self) -> Dict:
        """Create minimal fallback intents."""
        logger.warning("Using minimal fallback intents")
        return {
            "intents": [
                {
                    "tag": "greeting",
                    "patterns": ["hi", "hello"],
                    "responses": ["Hello! How can I help you today?"]
                },
                {
                    "tag": "fallback",
                    "patterns": [".*"],
                    "responses": ["I'm here to listen. Can you tell me more about how you're feeling?"]
                }
            ]
        }

    def _load_crisis_indicators(self) -> Dict:
        """Load comprehensive crisis detection indicators."""
        return {
            "immediate": [
                "kill myself", "suicide", "end my life", "i want to die", 
                "self-harm", "cutting", "overdose", "i'm going to kill myself"
            ],
            "escalating": [
                "can't go on", "hopeless", "worthless", "better off dead",
                "no reason to live", "nothing matters", "i give up"
            ],
            "physical": [
                "hurting myself", "harm myself", "injure myself", "self-injury"
            ],
            "planning": [
                "how to kill myself", "suicide plan", "ending it", "final solution"
            ]
        }

    def _initialize_models(self, model_cache: str):
        """Initialize and train models with caching support."""
        cache_exists = os.path.exists(model_cache)
        
        if cache_exists:
            try:
                self._load_cached_models(model_cache)
                logger.info("Loaded cached models")
                return
            except Exception as e:
                logger.warning(f"Failed to load cached models: {e}. Training new models...")
        
        # Process intents for training
        self._process_training_data()
        
        # Train enhanced models
        self._train_enhanced_models()
        
        # Cache models
        try:
            self._save_cached_models(model_cache)
            logger.info(f"Models cached to {model_cache}")
        except Exception as e:
            logger.warning(f"Failed to cache models: {e}")

    def _process_training_data(self):
        """Process training data with enhanced preprocessing."""
        self.words = []
        self.classes = []
        self.documents = []

        for intent in self.intents['intents']:
            for pattern in intent['patterns']:
                # Enhanced tokenization and cleaning
                word_list = self._advanced_tokenize(pattern)
                self.words.extend(word_list)
                self.documents.append((word_list, intent['tag']))
                if intent['tag'] not in self.classes:
                    self.classes.append(intent['tag'])

        # Enhanced word processing
        self.words = [self.lemmatizer.lemmatize(word.lower()) 
                     for word in self.words 
                     if (word not in ['?', '!', '.', ',', ';', ':', '"', "'"] 
                         and len(word) > 2 
                         and word not in self.stop_words)]
        
        self.words = sorted(list(set(self.words)))
        self.classes = sorted(list(set(self.classes)))
        
        # Encode labels
        self.label_encoder.fit(self.classes)
        
        logger.info(f"Processed {len(self.words)} unique words and {len(self.classes)} classes")

    def _advanced_tokenize(self, text: str) -> List[str]:
        """Advanced tokenization with contraction handling and emoji support."""
        # Handle contractions
        contractions = {
            "i'm": "i am", "you're": "you are", "he's": "he is", "she's": "she is",
            "it's": "it is", "we're": "we are", "they're": "they are", "i've": "i have",
            "you've": "you have", "we've": "we have", "they've": "they have",
            "i'd": "i would", "you'd": "you would", "he'd": "he would", "she'd": "she would",
            "we'd": "we would", "they'd": "they would", "i'll": "i will", "you'll": "you will",
            "he'll": "he will", "she'll": "she will", "we'll": "we will", "they'll": "they will",
            "won't": "will not", "can't": "can not", "don't": "do not", "isn't": "is not",
            "aren't": "are not", "wasn't": "was not", "weren't": "were not", "hasn't": "has not",
            "haven't": "have not", "hadn't": "had not", "wouldn't": "would not", "couldn't": "could not",
            "shouldn't": "should not", "mustn't": "must not"
        }
        
        for contraction, expanded in contractions.items():
            text = re.sub(r'\b' + re.escape(contraction) + r'\b', expanded, text, flags=re.IGNORECASE)
        
        # Tokenize
        tokens = word_tokenize(text.lower())
        
        # Remove URLs, emails, and special characters, keep only alphabetic tokens or emojis (if you had emoji support)
        tokens = [token for token in tokens if re.match(r'^[a-z]+$', token)] # Keep only alphabetic tokens
        
        return tokens

    def _train_enhanced_models(self):
        """Train enhanced models with multiple techniques."""
        # Create training data with bag of words
        training_data = []
        for document in self.documents:
            bag = self._create_bag_of_words(document[0])
            output_row = list(np.zeros(len(self.classes)))
            output_row[self.classes.index(document[1])] = 1
            training_data.append([bag, output_row])
        
        random.shuffle(training_data)
        train_x = np.array([item[0] for item in training_data])
        train_y = np.array([item[1] for item in training_data])
        
        # Enhanced TF-IDF Vectorizer with better parameters
        self.vectorizer = TfidfVectorizer(
            tokenizer=lambda text: [self.lemmatizer.lemmatize(w.lower()) 
                                for w in self._advanced_tokenize(text) 
                                if w not in self.stop_words],
            max_features=1000,
            ngram_range=(1, 2),  # Include bigrams
            min_df=1,
            max_df=0.95
        )
        
        # Prepare patterns for TF-IDF
        patterns_list = []
        tags_list = []
        for intent in self.intents['intents']:
            for pattern in intent['patterns']:
                patterns_list.append(pattern)
                tags_list.append(intent['tag'])
        
        # Fit and transform
        self.vectorizer.fit(patterns_list)
        X_tfidf = self.vectorizer.transform(patterns_list)
        
        # Encode labels for classification
        y_encoded = self.label_encoder.transform(tags_list)
        
        # Train Logistic Regression with enhanced parameters
        self.classifier = LogisticRegression(
            max_iter=2000,
            C=1.0,
            solver='liblinear',
            random_state=42,
            multi_class='ovr'
        )
        self.classifier.fit(X_tfidf, y_encoded)
        
        # Train similarity model for fallback enhancement
        self._train_similarity_model(patterns_list)
        
        logger.info("Enhanced models trained successfully")

    def _create_bag_of_words(self, word_list: List[str]) -> List[int]:
        """Create enhanced bag of words representation."""
        bag = [0] * len(self.words)
        word_patterns = [self.lemmatizer.lemmatize(word.lower()) 
                        for word in word_list if word.lower() in self.words]
        
        for word in word_patterns:
            if word in self.words:
                bag[self.words.index(word)] = 1
        
        return bag

    def _train_similarity_model(self, patterns_list: List[str]):
        """Train a similarity model for enhanced fallback responses."""
        self.similarity_vectorizer = TfidfVectorizer(
            max_features=500,
            stop_words='english',
            ngram_range=(1, 2)
        )
        
        similarity_matrix = self.similarity_vectorizer.fit_transform(patterns_list)
        self.pattern_embeddings = similarity_matrix.toarray()
        self.patterns_list = patterns_list
        
        logger.info("Similarity model trained for fallback enhancement")

    def _save_cached_models(self, model_cache: str):
        """Save trained models to cache file."""
        model_data = {
            'vectorizer': self.vectorizer,
            'classifier': self.classifier,
            'label_encoder': self.label_encoder,
            'words': self.words,
            'classes': self.classes,
            'similarity_vectorizer': self.similarity_vectorizer,
            'pattern_embeddings': self.pattern_embeddings,
            'patterns_list': self.patterns_list
        }
        
        with open(model_cache, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Models saved to cache: {model_cache}")

    def _load_cached_models(self, model_cache: str):
        """Load trained models from cache file."""
        with open(model_cache, 'rb') as f:
            model_data = pickle.load(f)
        
        # Restore model components
        self.vectorizer = model_data['vectorizer']
        self.classifier = model_data['classifier']
        self.label_encoder = model_data['label_encoder']
        self.words = model_data['words']
        self.classes = model_data['classes']
        self.similarity_vectorizer = model_data['similarity_vectorizer']
        self.pattern_embeddings = model_data['pattern_embeddings']
        self.patterns_list = model_data['patterns_list']

    def _advanced_sentiment_analysis(self, text: str) -> Dict[str, Any]:
        """Enhanced sentiment analysis with emotional granularity."""
        scores = self.sentiment_analyzer.polarity_scores(text)
        
        # Enhanced emotional categorization
        compound = scores['compound']
        
        if compound >= 0.5:
            emotional_state = 'very_positive'
        elif compound >= 0.05:
            emotional_state = 'positive'
        elif compound > -0.05:
            emotional_state = 'neutral'
        elif compound > -0.5:
            emotional_state = 'negative'
        else:
            emotional_state = 'very_negative'
        
        # Detect specific emotional keywords
        emotion_indicators = {
            'anxiety': len(re.findall(r'\b(anxious|worried|nervous|panic|stressed|overwhelm)\b', text.lower())),
            'anger': len(re.findall(r'\b(angry|frustrated|irritated|mad|furious|rage)\b', text.lower())),
            'sadness': len(re.findall(r'\b(sad|depressed|down|hopeless|empty|grieving)\b', text.lower())),
            'fear': len(re.findall(r'\b(scared|afraid|fear|terrified|anxious|panic)\b', text.lower())),
            'joy': len(re.findall(r'\b(happy|joy|excited|great|wonderful|amazing)\b', text.lower()))
        }
        
        dominant_emotion = max(emotion_indicators, key=emotion_indicators.get)
        
        return {
            'compound': compound,
            'emotional_state': emotional_state,
            'dominant_emotion': dominant_emotion,
            'intensity': emotion_indicators[dominant_emotion],
            'raw_scores': scores,
            'confidence': abs(compound)  # Higher absolute value = more confident sentiment
        }

    def _comprehensive_crisis_detection(self, text: str, context: List = None) -> Tuple[bool, str]:
        """
        Comprehensive crisis detection using multiple indicators.
        
        Returns: (is_crisis, crisis_type)
        """
        text_lower = text.lower()
        full_context = text
        if context:
            # Only use a few recent messages for crisis context to keep it relevant
            recent_context_text = ' '.join([msg['content'] for msg in context[-4:] if 'content' in msg])
            full_context += ' ' + recent_context_text
        full_context_lower = full_context.lower()
        
        # Immediate crisis keywords (highest priority)
        for indicator in self.crisis_indicators['immediate']:
            if indicator in full_context_lower:
                self.metrics['crisis_detections'] += 1
                return True, 'immediate'
        
        # Planning indicators
        for indicator in self.crisis_indicators['planning']:
            if indicator in full_context_lower:
                self.metrics['crisis_detections'] += 1
                return True, 'planning'
        
        # Sentiment-based crisis detection
        sentiment = self._advanced_sentiment_analysis(text)
        if sentiment['emotional_state'] == 'very_negative' and sentiment['intensity'] > 3:
            # Check for escalating patterns in context
            if context:
                recent_negative_count = sum(1 for msg in context[-4:] if 'very_negative' in str(self._advanced_sentiment_analysis(msg.get('content', '')).get('emotional_state', '')))
                if recent_negative_count >= 2:
                    self.metrics['crisis_detections'] += 1
                    return True, 'escalating'
        
        # Physical self-harm indicators
        for indicator in self.crisis_indicators['physical']:
            if indicator in text_lower:
                self.metrics['crisis_detections'] += 1
                return True, 'physical'
        
        return False, 'none'

    def _classify_intent_enhanced(self, sentence: str, context: List = None) -> Tuple[str, float]:
        """
        Enhanced intent classification with context awareness and confidence scoring.
        
        Returns: (intent_tag, confidence_score)
        """
        try:
            # Prepare enhanced input with context
            enhanced_input = self._enhance_input_with_context(sentence, context)
            
            # TF-IDF vectorization
            input_vector = self.vectorizer.transform([enhanced_input])
            
            # Predict with probability
            probabilities = self.classifier.predict_proba(input_vector)[0]
            max_prob_index = np.argmax(probabilities)
            
            # Ensure predicted_class is an integer index
            predicted_class_index = max_prob_index
            confidence = probabilities[max_prob_index]
            
            # Convert numerical label back to string tag
            predicted_tag = self.label_encoder.inverse_transform([predicted_class_index])[0]
            
            # Dynamic confidence threshold based on context length
            base_threshold = 0.75
            if context and len(context) > 4: # If there's some history, be slightly more lenient
                base_threshold = 0.65  
            
            if confidence >= base_threshold:
                return predicted_tag, confidence
            else:
                # Fallback to similarity-based matching for slightly lower confidence
                fallback_tag = self._similarity_based_fallback(enhanced_input)
                # If similarity also yields something, use it, else generic fallback
                if fallback_tag != "fallback":
                    # Assign a lower confidence for similarity-based match
                    return fallback_tag, confidence * 0.8 # Reduce confidence
                return "fallback", confidence # Default generic fallback
                
        except Exception as e:
            logger.error(f"Error in intent classification: {e}")
            return "fallback", 0.0

    def _enhance_input_with_context(self, sentence: str, context: List = None) -> str:
        """Enhance input with relevant context information."""
        if not context:
            return sentence
        
        # Extract recent relevant context (last few exchanges)
        recent_context_messages = context[-6:] # Keep last 6 messages
        
        # Combine user and bot parts from recent messages
        context_phrases = []
        for msg in recent_context_messages:
            if isinstance(msg, dict) and 'content' in msg:
                context_phrases.append(msg['content'])
            elif isinstance(msg, str): # Handle raw string context if passed (e.g., from console test)
                 context_phrases.append(msg.split(': ', 1)[1] if ': ' in msg else msg)

        enhanced_context_text = ' '.join(context_phrases)
        
        # Limit context length to prevent overwhelming the vectorizer
        if len(enhanced_context_text) > 150:
            enhanced_context_text = enhanced_context_text[-150:] # Take the most recent part
        
        return f"{sentence} {enhanced_context_text}".strip()

    def _similarity_based_fallback(self, input_text: str) -> str:
        """Find most similar pattern using cosine similarity for better fallbacks."""
        try:
            # Vectorize input
            input_vec = self.similarity_vectorizer.transform([input_text])
            input_embedding = input_vec.toarray().flatten()
            
            # Calculate similarities
            similarities = cosine_similarity([input_embedding], self.pattern_embeddings)[0]
            
            # Find most similar pattern
            most_similar_idx = np.argmax(similarities)
            similarity_score = similarities[most_similar_idx]
            
            if similarity_score > 0.3:  # Threshold for similarity
                most_similar_pattern = self.patterns_list[most_similar_idx]
                # Find corresponding intent
                for intent in self.intents['intents']:
                    if most_similar_pattern in intent['patterns']:
                        return intent['tag']
            
            return "fallback"  # Default generic fallback
            
        except Exception as e:
            logger.error(f"Error in similarity fallback: {e}")
            return "fallback"

    def get_response(self, user_input: str, context: List = None, user_profile: Dict = None) -> Dict[str, Any]:
        """
        Main response generation method with comprehensive analysis.
        
        Returns: {
            'response': str,
            'intent': str,
            'confidence': float,
            'sentiment': dict,
            'emotional_state': str,
            'is_crisis': bool,
            'crisis_type': str,
            'followup_suggestions': list,
            'metrics': dict
        }
        """
        self.metrics['total_interactions'] += 1
        self.conversation_state['last_interaction'] = datetime.now()
        
        if not user_input or not user_input.strip():
            return {
                'response': "I didn't catch that. Could you please say that again?",
                'intent': 'clarification',
                'confidence': 1.0,
                'sentiment': {'compound': 0.0, 'emotional_state': 'neutral'},
                'emotional_state': 'neutral',
                'is_crisis': False,
                'crisis_type': 'none',
                'followup_suggestions': ['Could you repeat that?', 'What did you mean?'],
                'metrics': {'response_time': 0.01}
            }
        
        start_time = datetime.now()
        
        try:
            # 1. Comprehensive crisis detection (highest priority)
            is_crisis, crisis_type = self._comprehensive_crisis_detection(user_input, context)
            
            if is_crisis:
                crisis_response = self._generate_crisis_response(crisis_type, context)
                return {
                    'response': crisis_response,
                    'intent': 'crisis_signal',
                    'confidence': 1.0,
                    'sentiment': self._advanced_sentiment_analysis(user_input),
                    'emotional_state': 'crisis',
                    'is_crisis': True,
                    'crisis_type': crisis_type,
                    'followup_suggestions': self._get_crisis_followup_resources(),
                    'metrics': {'response_time': (datetime.now() - start_time).total_seconds()}
                }
            
            # 2. Advanced sentiment analysis
            sentiment_analysis = self._advanced_sentiment_analysis(user_input)
            
            # 3. Enhanced intent classification
            intent_tag, confidence = self._classify_intent_enhanced(user_input, context)
            
            # 4. Generate personalized response
            response = self._generate_personalized_response(
                intent_tag, user_input, context, sentiment_analysis, confidence, user_profile
            )
            
            # 5. Update conversation state
            self._update_conversation_state(sentiment_analysis, intent_tag, user_input)
            
            # 6. Generate followup suggestions
            followup_suggestions = self._generate_followup_suggestions(intent_tag, sentiment_analysis)
            
            # 7. Update metrics
            self.metrics['confidence_scores'].append(confidence)
            if confidence < 0.7:
                self.metrics['fallback_rate'] += 1
            
            response_data = {
                'response': response,
                'intent': intent_tag,
                'confidence': round(confidence, 3),
                'sentiment': sentiment_analysis,
                'emotional_state': sentiment_analysis['emotional_state'],
                'is_crisis': False,
                'crisis_type': 'none',
                'followup_suggestions': followup_suggestions,
                'metrics': {
                    'response_time': round((datetime.now() - start_time).total_seconds(), 3),
                    'interaction_count': self.metrics['total_interactions']
                }
            }
            
            # Log interaction for monitoring
            self._log_interaction(user_input, response_data)
            
            return response_data
            
        except Exception as e:
            logger.error(f"Error generating response: {e}", exc_info=True) # Log full traceback
            return self._generate_error_response()

    def _generate_crisis_response(self, crisis_type: str, context: List = None) -> str:
        """Generate appropriate crisis response based on crisis type."""
        crisis_responses = {
            'immediate': [
                "I hear the urgency in your words and I want you to know your life matters. Please reach out for immediate help RIGHT NOW - call or text 988 (US Suicide & Crisis Lifeline) or your local emergency services. You're not alone in this.",
                "This sounds incredibly serious and urgent. Please call 988 right now - they're available 24/7 and trained for exactly these moments. You deserve immediate support and care."
            ],
            'planning': [
                "The fact that you're thinking about plans to harm yourself shows how much pain you're in. Please reach out to crisis support immediately - 988 is available 24/7. There are people who want to help you through this darkness.",
                "Having specific thoughts about ending your life is a sign you need immediate support. Please call 988 now. You're not alone and there are people ready to help you find another way forward."
            ],
            'physical': [
                "Hearing that you're thinking about physical harm to yourself breaks my heart. Please reach out for help immediately - call 988. You deserve safety and care, especially from yourself.",
                "Self-harm thoughts are a sign of deep pain. Please connect with crisis support right now at 988. There are safer ways to cope and people who can help you find them."
            ],
            'escalating': [
                "I can sense the depth of despair in what you're sharing. These feelings are incredibly heavy, but please know help is available right now. Call 988 - they're there for exactly these moments.",
                "The hopelessness you're describing sounds overwhelming. Please reach out to 988 immediately. Even in this darkness, there is support and hope available to you right now."
            ]
        }
        
        base_response = random.choice(crisis_responses.get(crisis_type, crisis_responses['escalating']))
        
        # Add context-aware elements if available
        if context and len(context) > 2:
            recent_context_text = ' '.join([msg['content'] for msg in context[-3:] if 'content' in msg]).lower()
            if any(word in recent_context_text for word in ['support', 'help', 'friend', 'family']):
                base_response += " Remember the people who care about you and want to support you through this."
            elif 'alone' in recent_context_text:
                base_response += " Even though you might feel alone right now, there are people and resources ready to support you."
        
        return base_response

    def _get_crisis_followup_resources(self) -> List[str]:
        """Get comprehensive crisis resources for followup."""
        return [
            "Immediate crisis support: Call or text 988 (US Suicide & Crisis Lifeline) - available 24/7",
            "National Alliance on Mental Illness (NAMI) Helpline: 1-800-950-NAMI (6264)",
            "Crisis Text Line: Text HOME to 741741 (US)",
            "International resources available at: https://findahelpline.com",
            "If you're not in immediate danger but need support, your local mental health crisis team can help"
        ]

    def _generate_personalized_response(self, intent_tag: str, user_input: str, 
                                    context: List, sentiment: Dict, confidence: float,
                                    user_profile: Dict = None) -> str:
        """Generate personalized response based on multiple factors."""
        # Get base response
        base_response = self._get_base_response(intent_tag, user_input, sentiment)
        
        # Personalization layers
        response = base_response
        
        # 1. Context personalization
        if context:
            response = self._add_context_personalization(response, context, sentiment)
        
        # 2. User profile personalization
        if user_profile:
            response = self._add_profile_personalization(response, user_profile)
        
        # 3. Confidence-based adaptation
        if confidence < 0.8:
            response = self._add_uncertainty_handling(response, confidence)
        
        # 4. Emotional state adaptation
        response = self._adapt_to_emotional_state(response, sentiment)
        
        # 5. Cultural sensitivity (if profile available)
        if user_profile and user_profile.get('cultural_context'):
            response = self._add_cultural_sensitivity(response, user_profile['cultural_context'])
        
        # 6. Length and complexity adaptation
        response = self._optimize_response_length(response, user_input)
        
        return response

    def _get_base_response(self, intent_tag: str, user_input: str, sentiment: Dict) -> str:
        """Get base response for the identified intent."""
        for intent in self.intents['intents']:
            if intent['tag'] == intent_tag:
                # Select response based on sentiment
                responses = intent['responses']
                if sentiment['emotional_state'] in ['very_negative', 'negative']:
                    # Prioritize more empathetic responses
                    empathetic_responses = [r for r in responses if any(word in r.lower() 
                        for word in ['sorry', 'understand', 'validate', 'acknowledge', 'hear'])]
                    if empathetic_responses:
                        return random.choice(empathetic_responses)
                
                return random.choice(responses)
        
        # Fallback response generation
        return self._generate_contextual_fallback(user_input, sentiment)

    def _add_context_personalization(self, response: str, context: List, sentiment: Dict) -> str:
        """Add context-aware personalization to response."""
        if len(context) < 2:
            return response
        
        # Analyze recent conversation themes
        recent_context_messages = context[-6:] if len(context) > 6 else context
        recent_text = ' '.join([msg['content'] for msg in recent_context_messages if 'content' in msg]).lower()
        
        # Reference previous emotional states
        emotional_contexts = {
            'anxiety': ['anxious', 'stressed', 'worried', 'nervous', 'overwhelmed'],
            'depression': ['sad', 'depressed', 'down', 'hopeless', 'empty', 'low'],
            'positive': ['happy', 'good', 'great', 'excited', 'joy', 'grateful'],
            'stress': ['stress', 'pressure', 'overwhelm', 'busy', 'deadline']
        }
        
        for emotion, keywords in emotional_contexts.items():
            if any(keyword in recent_text for keyword in keywords):
                if emotion == 'anxiety' and 'anxious' not in response.lower():
                    return f"I remember you mentioned feeling {emotion} earlier. {response}"
                elif emotion == 'depression' and 'sad' not in response.lower():
                    return f"Building on what you shared about feeling {emotion}, {response}"
                elif emotion == 'positive' and not any(word in response.lower() 
                    for word in ['happy', 'great', 'wonderful']):
                    return f"I'm glad to hear you're feeling better after our earlier conversation about {emotion}. {response}"
                elif emotion == 'stress' and 'stress' not in response.lower():
                    return f"Continuing from what you shared about {emotion}, {response}"
        
        # General continuity
        if len(recent_context_messages) >= 4:
            return f"Following our conversation, {response[0].lower() + response[1:] if response else response}"
        
        return response

    def _add_profile_personalization(self, response: str, user_profile: Dict) -> str:
        """Personalize response based on user profile."""
        if user_profile.get('name'):
            # Use name occasionally for warmth
            if random.random() < 0.3:  # 30% chance
                name = user_profile['name'].split()[0]  # First name only
                if not response.lower().startswith(f"{name.lower()},"):
                    response = f"{name}, {response}"
        
        if user_profile.get('preferred_topics'):
            topics = user_profile['preferred_topics']
            if 'breathing' in topics and 'breathe' not in response.lower():
                if random.random() < 0.4:
                    response += " We could also try a breathing exercise if you'd like."
        
        if user_profile.get('communication_style') == 'direct':
            # Make responses more concise
            sentences = response.split('. ')
            if len(sentences) > 2:
                response = '. '.join(sentences[:2]) + '.'
        
        return response

    def _add_uncertainty_handling(self, response: str, confidence: float) -> str:
        """Adapt response when confidence is low."""
        if confidence < 0.6:
            uncertainty_phrases = [
                "If I understand correctly",
                "It sounds like you might be saying",
                "I want to make sure I understand",
                "Let me know if I'm understanding this right"
            ]
            prefix = random.choice(uncertainty_phrases) + ", "
            if not response.lower().startswith(prefix.lower()):
                response = prefix + response[0].lower() + response[1:] if response else response
        
        return response

    def _adapt_to_emotional_state(self, response: str, sentiment: Dict) -> str:
        """Adapt response based on user's emotional state."""
        emotional_state = sentiment['emotional_state']
        
        if emotional_state in ['very_negative', 'negative']:
            # Add validation and empathy
            if not any(word in response.lower() for word in ['valid', 'understand', 'acknowledge', 'hear']):
                empathy_prefixes = [
                    "I hear how difficult this feels for you. ",
                    "It's completely valid to feel this way. ",
                    "Thank you for sharing this with me. "
                ]
                prefix = random.choice(empathy_prefixes)
                response = prefix + response
        
        elif emotional_state in ['positive', 'very_positive']:
            # Amplify positivity
            if not any(word in response.lower() for word in ['wonderful', 'celebrate', 'great', 'happy']):
                positive_suffixes = [
                    " That's something to celebrate!",
                    " I'm genuinely happy to hear that.",
                    " Moments like these are so valuable."
                ]
                if random.random() < 0.5:
                    response += random.choice(positive_suffixes)
        
        return response

    def _add_cultural_sensitivity(self, response: str, cultural_context: str) -> str:
        """Add cultural sensitivity to responses."""
        cultural_adaptations = {
            'collectivist': [
                "Remember that your community and loved ones care about you deeply.",
                "In many cultures, reaching out for support is seen as strength."
            ],
            'individualist': [
                "Your individual journey and feelings matter.",
                "It's important to honor your personal experience."
            ],
            'religious': [
                "Many spiritual traditions offer comfort in difficult times.",
                "You might find solace in your faith community or practices."
            ]
        }
        
        if cultural_context in cultural_adaptations and random.random() < 0.3:
            adaptation = random.choice(cultural_adaptations[cultural_context])
            # Check if adaptation is already present to avoid repetition
            if not any(adaptation in response for adaptation_list in cultural_adaptations.values() for adaptation in adaptation_list):
                # Insert at appropriate point
                sentences = response.split('. ')
                if len(sentences) > 1:
                    insert_idx = min(1, len(sentences) - 1) # Insert after first sentence
                    sentences.insert(insert_idx, adaptation)
                    response = '. '.join(sentences)
        
        return response

    def _optimize_response_length(self, response: str, user_input: str) -> str:
        """Optimize response length based on user input characteristics."""
        user_input_length = len(self._advanced_tokenize(user_input))
        
        # If user input is very short, provide slightly more detail
        if user_input_length < 4:
            if len(response.split()) < 15:
                # Add gentle expansion if response is too brief
                expansions = [
                    " Take your time - there's no rush.",
                    " I'm here with you in this moment.",
                    " Your feelings are important to me."
                ]
                if random.random() < 0.4:
                    response += random.choice(expansions)
        
        # If user input is very long, keep response more concise
        elif user_input_length > 30:
            sentences = response.split('. ')
            if len(sentences) > 3:
                response = '. '.join(sentences[:2]) + '.'
        
        # Ensure minimum response length for important topics
        important_topics = ['anxiety', 'depression', 'crisis', 'trauma', 'grief']
        current_intent_tag, _ = self._classify_intent_enhanced(user_input) # Get intent tag
        if any(topic in current_intent_tag for topic in important_topics) and len(response.split()) < 12:
            # Add depth for important topics
            depth_additions = {
                'anxiety': " Anxiety can feel overwhelming, but there are strategies that can help manage these feelings.",
                'depression': " Depression is a real medical condition that deserves compassionate care and treatment.",
                'trauma': " Trauma has lasting effects, but recovery and healing are possible with proper support.",
                'grief': " Grief is a natural process that takes time, and all feelings in this journey are valid."
            }
            if current_intent_tag in depth_additions:
                if not any(phrase in response for phrase in depth_additions.values()):
                    response += depth_additions[current_intent_tag]
        
        return response

    def _generate_contextual_fallback(self, user_input: str, sentiment: Dict) -> str:
        """Generate intelligent fallback responses based on context and sentiment."""
        fallback_templates = {
            'neutral': [
                "I'm here to listen and support you. Could you tell me more about what's on your mind?",
                "I want to understand how you're feeling. What would help you feel heard right now?",
                "Thank you for sharing with me. What would be most helpful for you to talk about?"
            ],
            'negative': [
                "I can hear that you're carrying something heavy. I'm here to listen without judgment.",
                "It sounds like you're going through something difficult. Would you like to share more about what you're experiencing?",
                "Your feelings matter to me. I'm here to provide support as you navigate whatever you're facing."
            ],
            'positive': [
                "That's wonderful to hear! I'd love to hear more about what's bringing you joy.",
                "I'm happy to share in this positive moment with you. What made this experience special?",
                "Celebrating these good moments is so important. What would you like to focus on next?"
            ],
            'anxious': [ # Specific to dominant emotion
                "I can sense some anxiety in what you're sharing. Would you like to explore what's feeling overwhelming?",
                "Anxiety can make things feel bigger than they are. I'm here to help you sort through this together.",
                "It sounds like your mind might be racing. Would a breathing exercise or grounding technique help?"
            ]
        }
        
        # Determine fallback category
        category = 'neutral'
        if sentiment['dominant_emotion'] in ['anxiety', 'sadness', 'anger', 'fear']: # Use dominant emotion if specific
            category = 'anxious' if sentiment['dominant_emotion'] == 'anxiety' else 'negative'
        elif sentiment['emotional_state'] in ['very_negative', 'negative']:
            category = 'negative'
        elif sentiment['emotional_state'] in ['positive', 'very_positive']:
            category = 'positive'
        
        base_response = random.choice(fallback_templates.get(category, fallback_templates['neutral']))
        
        # Add gentle guidance
        guidance_options = [
            " Take your time - there's no right or wrong way to express what you're feeling.",
            " You don't have to have all the words. I'm here to listen to whatever comes up.",
            " Sometimes it helps just to start with how you're feeling in this moment."
        ]
        
        if random.random() < 0.5:
            base_response += " " + random.choice(guidance_options)
        
        return base_response

    def _update_conversation_state(self, sentiment: Dict, intent_tag: str, user_input: str):
        """Update conversation state tracking."""
        # Track emotional history
        self.conversation_state['emotional_history'].append({
            'timestamp': datetime.now(),
            'sentiment': sentiment['emotional_state'],
            'intensity': sentiment['intensity'],
            'dominant_emotion': sentiment['dominant_emotion'],
            'user_input_sentiment_compound': sentiment['compound'] # Store compound score for trend
        })
        
        # Track topics
        topic = intent_tag if intent_tag != 'fallback' else sentiment['dominant_emotion']
        self.conversation_state['topic_history'].append({
            'topic': topic,
            'timestamp': datetime.now(),
            'sentiment_context': sentiment['emotional_state']
        })
        
        # Update user preferences based on interaction patterns
        if sentiment['emotional_state'] in ['positive', 'very_positive']:
            if 'positive_interactions' not in self.conversation_state:
                self.conversation_state['positive_interactions'] = 0
            self.conversation_state['positive_interactions'] += 1
        
        # Detect communication preferences based on user input length
        input_length = len(self._advanced_tokenize(user_input))
        if input_length < 5:
            if 'prefers_brief' not in self.user_profile:
                self.user_profile['prefers_brief'] = 0
            self.user_profile['prefers_brief'] += 1
        elif input_length > 20:
            if 'prefers_detailed' not in self.user_profile:
                self.user_profile['prefers_detailed'] = 0
            self.user_profile['prefers_detailed'] += 1

    def _generate_followup_suggestions(self, intent_tag: str, sentiment: Dict) -> List[str]:
        """Generate intelligent followup suggestions."""
        suggestions = []
        
        # Intent-specific followups
        followup_mapping = {
            'anxiety': [
                "Would you like to try a breathing exercise together?",
                "What usually helps when you feel anxious?",
                "Are there specific triggers you've noticed?"
            ],
            'depression': [
                "What activities usually bring you some comfort?",
                "Have you noticed any patterns in when you feel this way?",
                "Would you like information about depression support?"
            ],
            'stress': [
                "What are your biggest stressors right now?",
                "Would a prioritization exercise be helpful?",
                "Are there boundaries you could set to reduce stress?"
            ],
            'relationships': [
                "What would feel like a positive step in this relationship?",
                "Would you like communication strategies?",
                "Are there boundaries that might help?"
            ],
            'resources': [
                "Would you like help finding local therapists?",
                "Are you interested in online support options?",
                "What type of professional support interests you most?"
            ]
        }
        
        if intent_tag in followup_mapping:
            suggestions.extend(followup_mapping[intent_tag])
        
        # Sentiment-based suggestions
        if sentiment['emotional_state'] in ['very_negative', 'negative']:
            suggestions.extend([
                "Would you like some grounding techniques?",
                "Is there anything specific weighing on you right now?",
                "Would you like resources for additional support?"
            ])
        elif sentiment['emotional_state'] in ['positive', 'very_positive']:
            suggestions.extend([
                "What made this moment positive for you?",
                "How can we build on this positive feeling?",
                "What would help maintain this sense of well-being?"
            ])
        
        # General engagement
        if not suggestions or random.random() < 0.3:
            suggestions.append("Is there anything else on your mind?")
            suggestions.append("How are you feeling about what we just discussed?")
        
        return random.sample(suggestions, min(2, len(suggestions)))

    def _log_interaction(self, user_input: str, response_data: Dict):
        """Log interaction for monitoring and improvement."""
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'user_input': user_input[:100],  # Truncate for logging
            'intent': response_data['intent'],
            'confidence': response_data['confidence'],
            'sentiment': response_data['sentiment']['emotional_state'],
            'is_crisis': response_data['is_crisis'],
            'response_length': len(response_data['response'].split())
        }
        
        # In production, you might want to save to a database or file
        logger.info(f"Interaction logged: {log_entry['intent']} (confidence: {log_entry['confidence']:.2f})")

    def _generate_error_response(self) -> Dict[str, Any]:
        """Generate graceful error response."""
        return {
            'response': "I apologize, but I'm having a technical difficulty right now. I'm still here for you though. Could you please try sharing your thoughts again? Your feelings matter to me.",
            'intent': 'technical_error',
            'confidence': 0.0,
            'sentiment': {'compound': 0.0, 'emotional_state': 'neutral'},
            'emotional_state': 'neutral',
            'is_crisis': False,
            'crisis_type': 'none',
            'followup_suggestions': ['Could you try again?', 'What would you like to talk about?'],
            'metrics': {'response_time': 0.01, 'error': True}
        }

    def get_conversation_insights(self) -> Dict[str, Any]:
        """Get comprehensive conversation insights and analytics."""
        if not self.conversation_state['emotional_history']:
            return {'status': 'no_data'}
        
        emotional_history = list(self.conversation_state['emotional_history'])
        insights = {
            'session_duration_seconds': (datetime.now() - self.conversation_state['session_start']).total_seconds(),
            'total_interactions': self.metrics['total_interactions'],
            'emotional_trend': self._analyze_emotional_trend(emotional_history),
            'dominant_topics': self._analyze_dominant_topics(),
            'sentiment_evolution': self._analyze_sentiment_evolution(emotional_history),
            'engagement_metrics': self._calculate_engagement_metrics(),
            'recommendations': self._generate_conversation_recommendations(emotional_history),
            'health_score': self._calculate_conversation_health_score(emotional_history)
        }
        
        return insights

    def _analyze_emotional_trend(self, history: List[Dict]) -> Dict:
        """Analyze emotional trends over the conversation."""
        if len(history) < 2:
            return {'trend': 'insufficient_data', 'direction': 'neutral', 'score_change': 0}
        
        # Use compound scores for a more granular trend
        compound_scores = [h['user_input_sentiment_compound'] for h in history]
        
        if len(compound_scores) < 2:
            return {'trend': 'insufficient_data', 'direction': 'neutral', 'score_change': 0}

        start_score = compound_scores[0]
        end_score = compound_scores[-1]
        score_change = end_score - start_score
        
        trend_direction = 'stable'
        if score_change > 0.2: # Significant positive change
            trend_direction = 'improving'
        elif score_change < -0.2: # Significant negative change
            trend_direction = 'declining'
        
        return {
            'trend': trend_direction,
            'current_state': history[-1]['emotional_state'],
            'score_change': round(score_change, 3),
            'average_sentiment': round(np.mean(compound_scores), 3)
        }

    def _analyze_dominant_topics(self) -> List[Dict]:
        """Analyze most frequent conversation topics."""
        topics = list(self.conversation_state['topic_history'])
        if not topics:
            return []
        
        topic_counts = defaultdict(int)
        for topic_entry in topics:
            topic_counts[topic_entry['topic']] += 1
        
        # Get top topics
        sorted_topics = sorted(topic_counts.items(), key=lambda x: x[1], reverse=True)
        
        total_topics = len(topics)
        top_topics_data = []
        for topic, count in sorted_topics[:3]: # Top 3 topics
            top_topics_data.append({
                'topic': topic,
                'frequency': count,
                'percentage': round((count/total_topics)*100, 1)
            })
        
        return top_topics_data

    def _analyze_sentiment_evolution(self, history: List[Dict]) -> Dict:
        """Analyze how sentiment has evolved over time."""
        if len(history) < 3:
            return {'evolution': 'insufficient_data', 'pattern': 'neutral', 'sentiment_change': 0.0}
        
        compounds = [h['user_input_sentiment_compound'] for h in history]
        
        evolution = {
            'initial_sentiment_compound': round(compounds[0], 3),
            'current_sentiment_compound': round(compounds[-1], 3),
            'sentiment_change': round(compounds[-1] - compounds[0], 3),
            'volatility': round(np.std(compounds), 3) if len(compounds) > 1 else 0
        }
        
        if evolution['sentiment_change'] > 0.2:
            evolution['pattern'] = 'improving'
        elif evolution['sentiment_change'] < -0.2:
            evolution['pattern'] = 'declining'
        else:
            evolution['pattern'] = 'stable'
        
        return evolution

    def _calculate_engagement_metrics(self) -> Dict:
        """Calculate user engagement metrics."""
        total = self.metrics['total_interactions']
        if total == 0:
            return {'engagement_score': 0, 'average_confidence': 0, 'fallback_rate': 0, 'positive_interaction_rate': 0, 'topic_diversity_score': 0}
        
        avg_confidence = np.mean(self.metrics['confidence_scores']) if self.metrics['confidence_scores'] else 0
        fallback_rate_percent = (self.metrics['fallback_rate'] / total) * 100
        
        positive_interactions_count = self.conversation_state.get('positive_interactions', 0)
        positive_interaction_rate = (positive_interactions_count / total) * 100
        
        unique_topics = len(set(t['topic'] for t in self.conversation_state['topic_history']))
        # Normalize topic diversity (e.g., if you expect up to 5 diverse topics in a session)
        topic_diversity_score = min(unique_topics / 5 * 100, 100) 
        
        # Calculate engagement score (weighted average)
        engagement_score = (
            (avg_confidence * 0.40) +  # 40% from confidence in understanding
            ((1 - fallback_rate_percent/100) * 0.30) +  # 30% from successful intent recognition
            (min(positive_interaction_rate/100, 1.0) * 0.20) +  # 20% from positive interactions
            (min(topic_diversity_score/100, 1.0) * 0.10)  # 10% from topic diversity
        ) * 100
        
        return {
            'engagement_score': round(engagement_score, 1),
            'average_confidence': round(avg_confidence, 3),
            'fallback_rate': round(fallback_rate_percent, 1),
            'positive_interaction_rate': round(positive_interaction_rate, 1),
            'topic_diversity_score': round(topic_diversity_score, 1)
        }

    def _generate_conversation_recommendations(self, history: List[Dict]) -> List[str]:
        """Generate personalized recommendations based on conversation patterns."""
        recommendations = []
        
        if len(history) >= 4:
            recent_emotions = [h['emotional_state'] for h in history[-4:]]
            if recent_emotions.count('negative') >= 3 or recent_emotions.count('very_negative') >= 2:
                recommendations.append(
                    "Consider exploring professional support options - your feelings deserve specialized care."
                )
            
            if len(set(recent_emotions)) == 1 and recent_emotions[0] in ['negative', 'very_negative']:
                recommendations.append(
                    "It might be helpful to try some grounding techniques or reach out to your support network."
                )
        
        # Topic-based recommendations
        topics = [t['topic'] for t in self.conversation_state['topic_history']]
        if topics.count('anxiety') >= 2:
            recommendations.append("Breathing exercises and mindfulness practices can be helpful for anxiety.")
        
        if topics.count('depression') >= 2:
            recommendations.append(
                "Connecting with a mental health professional can provide specialized support for depression."
            )
        
        # If no resources discussed, suggest it
        resource_tags = ['resources', 'therapy', 'counseling']
        if not any(topic in topics for topic in resource_tags):
            recommendations.append(
                "Remember that professional support is available whenever you feel ready to explore it."
            )
        
        # General wellness (if not already covered)
        if len(topics) > 0 and random.random() < 0.3 and not recommendations:
            recommendations.append(
                "Small daily practices like gratitude journaling or gentle movement can support mental well-being."
            )
        
        return recommendations[:3]  # Limit to top 3 recommendations

    def _calculate_conversation_health_score(self, history: List[Dict]) -> float:
        """Calculate overall conversation health score (0-100)."""
        if not history:
            return 50.0  # Neutral starting point
        
        scores = []
        
        # Sentiment balance (40% weight) - average compound score
        compound_scores = [h['user_input_sentiment_compound'] for h in history]
        avg_compound = np.mean(compound_scores)
        sentiment_balance_score = (avg_compound + 1) / 2 * 100 # Normalize to 0-100
        scores.append(sentiment_balance_score * 0.4)
        
        # Engagement quality (20% weight) - based on average confidence
        avg_confidence = np.mean(self.metrics['confidence_scores']) if self.metrics['confidence_scores'] else 0
        confidence_score = avg_confidence * 100
        scores.append(confidence_score * 0.2)
        
        # Crisis safety (20% weight)
        # Count crisis triggers, if any, heavily penalize
        crisis_detected_count = self.metrics['crisis_detections']
        safety_score = max(0, 100 - (crisis_detected_count * 50)) # 50 points deduction per crisis detection
        scores.append(safety_score * 0.2)
        
        # Topic exploration (20% weight) - diversity of topics covered
        unique_topics = len(set(t['topic'] for t in self.conversation_state['topic_history']))
        topic_exploration_score = min(unique_topics / 5 * 100, 100) # Max 5 unique topics for full score
        scores.append(topic_exploration_score * 0.2)
        
        return round(sum(scores), 1)

    def reset_conversation_state(self):
        """Reset conversation state for new session."""
        self.conversation_state = {
            'emotional_history': deque(maxlen=10),
            'topic_history': deque(maxlen=5),
            'user_preferences': {},
            'session_start': datetime.now(),
            'last_interaction': datetime.now()
        }
        # Also reset user profile for a fresh start if desired, or keep parts
        self.user_profile = {
            'name': None,
            'preferred_topics': [],
            'communication_style': 'empathetic',
            'cultural_context': None
        }
        # Reset metrics for the session as well
        self.metrics = {
            'total_interactions': 0,
            'confidence_scores': [],
            'fallback_rate': 0,
            'crisis_detections': 0
        }
        logger.info("Conversation state and session metrics reset")

    def update_user_profile(self, profile_data: Dict):
        """Update user profile with new information."""
        self.user_profile.update(profile_data)
        logger.info(f"Updated user profile: {profile_data}")

    def get_metrics_summary(self) -> Dict:
        """Get comprehensive metrics summary."""
        total_interactions = self.metrics['total_interactions']
        if total_interactions == 0:
            return {'status': 'no_data'}
        
        avg_confidence = np.mean(self.metrics['confidence_scores']) if self.metrics['confidence_scores'] else 0
        fallback_rate = (self.metrics['fallback_rate'] / total_interactions) * 100
        crisis_rate = (self.metrics['crisis_detections'] / total_interactions) * 100
        
        return {
            'total_interactions': total_interactions,
            'average_confidence': round(avg_confidence, 3),
            'fallback_rate': round(fallback_rate, 2),
            'crisis_detection_rate': round(crisis_rate, 2),
            'recent_confidence_trend': self.metrics['confidence_scores'][-5:] if len(self.metrics['confidence_scores']) >= 5 else [],
            'performance_health': 'good' if avg_confidence > 0.7 and fallback_rate < 30 else 'needs_attention'
        }

# Standalone testing with enhanced features
if __name__ == '__main__':
    print("Initializing Mental Health Chatbot...")
    try:
        bot = MentalHealthChatbot()
        print("✅ Mental Health Chatbot is ready!")
        print("\n🧠 Features included:")
        print("   • Advanced context awareness")
        print("   • Comprehensive crisis detection")
        print("   • Emotional state tracking")
        print("   • Personalized responses")
        print("   • Conversation analytics")
        print("   • Cultural sensitivity")
        print("\n💬 Try these examples:")
        print("   • 'I'm feeling really anxious about work'")
        print("   • 'I had a good day today'")
        print("   • 'I want to hurt myself' (triggers crisis response)")
        print("\nType 'quit' to exit, 'insights' for conversation analysis, 'reset' to start over\n")
        
        conversation_context = [] # Store as dictionaries for rich context
        
        while True:
            try:
                user_input = input("\nYou: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'bye']:
                    print("\n🤝 Take care of yourself. I'm here whenever you need support.")
                    print("💡 Conversation insights:")
                    insights = bot.get_conversation_insights()
                    print(f"   Session duration: {insights.get('session_duration_seconds', 0)/60:.1f} minutes")
                    print(f"   Emotional trend: {insights.get('emotional_trend', {}).get('trend', 'neutral')}")
                    print(f"   Health score: {insights.get('health_score', 50)}/100")
                    break
                
                elif user_input.lower() == 'reset':
                    bot.reset_conversation_state()
                    conversation_context = []
                    print("🔄 Conversation reset. How can I support you?")
                    continue
                
                elif user_input.lower() == 'insights':
                    insights = bot.get_conversation_insights()
                    print("\n📊 Conversation Insights:")
                    print(f"   Duration: {insights.get('session_duration_seconds', 0)/60:.1f} minutes")
                    print(f"   Total messages: {insights.get('total_interactions', 0)}")
                    print(f"   Emotional trend: {insights.get('emotional_trend', {}).get('trend', 'neutral')} (change: {insights.get('emotional_trend', {}).get('score_change', 0):.2f})")
                    
                    dominant_topics = insights.get('dominant_topics', [])
                    if dominant_topics:
                        print(f"   Dominant topics: {', '.join([f'{t['topic']} ({t['percentage']}%)' for t in dominant_topics])}")
                    else:
                        print("   Dominant topics: None")

                    print(f"   Engagement Score: {insights.get('engagement_metrics', {}).get('engagement_score', 0):.1f}%")
                    print(f"   Health score: {insights.get('health_score', 50):.1f}/100")
                    
                    recommendations = insights.get('recommendations', [])
                    if recommendations:
                        print("   💡 Recommendations:")
                        for rec in recommendations:
                            print(f"     - {rec}")
                    else:
                        print("   💡 Recommendations: None at this time.")
                    continue
                
                if not user_input:
                    print("Bot: I didn't hear you. What would you like to talk about?")
                    continue
                
                # Add user input to context
                conversation_context.append({'role': 'user', 'content': user_input})
                if len(conversation_context) > 12: # Keep last 12 messages for richer context
                    conversation_context = conversation_context[-12:]
                
                # Get enhanced response
                start_response_time = datetime.now()
                response_data = bot.get_response(user_input, conversation_context)
                response_time = (datetime.now() - start_response_time).total_seconds()
                
                # Display response
                print(f"\nBot: {response_data['response']}")
                print(f"   🤖 Intent: {response_data['intent']} (confidence: {response_data['confidence']:.2f})")
                print(f"   😊 Mood: {response_data['emotional_state']} (compound: {response_data['sentiment']['compound']:.2f})")
                
                if response_data['is_crisis']:
                    print("   🚨 CRISIS DETECTED - Please seek immediate professional help")
                
                # Add bot response to context
                conversation_context.append({'role': 'bot', 'content': response_data['response']})
                
                # Show suggestions occasionally
                if response_data['followup_suggestions']:
                    print(f"   💡 Suggestions: {'; '.join(response_data['followup_suggestions'])}")
                
                print(f"   ⏱️ Response time: {response_time:.2f}s")
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye! Take care of yourself.")
                break
            except Exception as e:
                logger.error(f"\n❌ An unexpected error occurred during interaction: {e}", exc_info=True)
                print(f"\n❌ Sorry, I encountered an error: {str(e)}")
                print("   Please try again or reach out for support if needed.")
                continue
    
    except Exception as e:
        logger.critical(f"❌ Failed to initialize chatbot: {e}", exc_info=True)
        print(f"\nCRITICAL ERROR: Chatbot could not start: {e}")
        print("Please ensure all NLTK data is downloaded and all Python dependencies are installed correctly.")