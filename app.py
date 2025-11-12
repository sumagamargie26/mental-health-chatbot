# app.py
from flask import Flask, render_template, request, jsonify, session
from flask_session import Session
from datetime import datetime
import os
import logging
from chatbot import MentalHealthChatbot

# Configure logging for Flask app
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)

# --- Improved Flask Session Configuration ---
# Generate a strong secret key for session management
app.secret_key = 'your-very-secret-key-change-in-production-2025-mental-health-bot'

# Session configuration with proper directory handling
SESSION_DIR = os.path.join(os.getcwd(), '.flask_session')
app.config['SESSION_TYPE'] = 'filesystem'
app.config['SESSION_FILE_DIR'] = SESSION_DIR
app.config['SESSION_PERMANENT'] = False
app.config['SESSION_USE_SIGNER'] = True
app.config['SESSION_COOKIE_SECURE'] = False  # Set to True if using HTTPS
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'

# Create session directory if it doesn't exist
if not os.path.exists(SESSION_DIR):
    try:
        os.makedirs(SESSION_DIR, exist_ok=True)
        logger.info(f"Created session directory: {SESSION_DIR}")
    except Exception as e:
        logger.error(f"Failed to create session directory {SESSION_DIR}: {e}")
        # Fallback to temporary directory
        app.config['SESSION_FILE_DIR'] = os.path.join(os.environ.get('TEMP', '/tmp'), 'flask_session')
        if not os.path.exists(app.config['SESSION_FILE_DIR']):
            os.makedirs(app.config['SESSION_FILE_DIR'], exist_ok=True)
        logger.info(f"Using fallback session directory: {app.config['SESSION_FILE_DIR']}")

# Initialize Flask-Session
Session(app)
# --- End Flask Session Configuration ---

# Initialize chatbot globally
try:
    bot = MentalHealthChatbot()
    logger.info("MentalHealthChatbot initialized successfully")
except Exception as e:
    logger.critical(f"Failed to initialize MentalHealthChatbot: {e}", exc_info=True)
    bot = None  # Set to None if initialization fails

def init_session_data():
    """Initializes or ensures necessary session data exists."""
    if 'chat_history' not in session:
        session['chat_history'] = []  # Stores list of {'role': 'user/bot', 'content': str, 'timestamp': str}
    if 'chat_id' not in session:
        session['chat_id'] = f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}"  # Unique ID for this conversation
    if 'user_profile' not in session:
        session['user_profile'] = {}  # For personalization data

@app.route('/')
def home():
    init_session_data()
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    init_session_data()
    user_message = request.json.get('message', '').strip()
    
    if not user_message:
        return jsonify({'error': 'No message provided'}), 400
    
    if bot is None:
        return jsonify({
            'response': 'I apologize, but the chatbot system is temporarily unavailable. Please try again in a moment or contact support.',
            'intent': 'system_error',
            'confidence': 0.0,
            'sentiment': 'neutral',
            'is_crisis': False,
            'suggestions': []
        }), 503
    
    try:
        # Prepare context for the chatbot's get_response method
        # The context should be a list of dicts: [{'role': 'user/bot', 'content': 'message'}]
        context_for_bot = session['chat_history'][-8:]  # Pass last 8 messages as context
        
        # Get response from the enhanced chatbot
        response_data = bot.get_response(
            user_message, 
            context=context_for_bot, 
            user_profile=session['user_profile']
        )
        
        # Add user message to history
        session['chat_history'].append({
            'role': 'user',
            'content': user_message,
            'timestamp': datetime.now().strftime('%H:%M')
        })
        
        # Add bot response to history
        session['chat_history'].append({
            'role': 'bot',
            'content': response_data['response'],
            'timestamp': datetime.now().strftime('%H:%M')
        })
        
        # Limit history size to prevent session bloat
        if len(session['chat_history']) > 20:  # Keep maximum of 20 messages in history
            session['chat_history'] = session['chat_history'][-20:]
        
        session.modified = True  # Mark session as modified to ensure it's saved
        
        return jsonify({
            'response': response_data['response'],
            'intent': response_data['intent'],
            'confidence': response_data['confidence'],
            'sentiment': response_data['emotional_state'],  # Use emotional_state from chatbot
            'is_crisis': response_data['is_crisis'],
            'suggestions': response_data['followup_suggestions']
        })
    
    except Exception as e:
        logger.error(f"Error processing chat request: {e}", exc_info=True)
        return jsonify({
            'response': 'I apologize, but I encountered an unexpected issue. Please try again or contact support if the problem persists.',
            'intent': 'error',
            'confidence': 0.0,
            'sentiment': 'neutral',
            'is_crisis': False,
            'suggestions': ['Could you try again?', 'What would you like to talk about?']
        }), 500

@app.route('/insights')
def insights():
    init_session_data()
    if bot is None:
        return jsonify({'error': 'Chatbot system not initialized'}), 500
    
    try:
        insights_data = bot.get_conversation_insights()
        return jsonify(insights_data)
    except Exception as e:
        logger.error(f"Error generating insights: {e}", exc_info=True)
        return jsonify({'error': 'Unable to generate insights at this time'}), 500

@app.route('/new_chat')
def new_chat():
    try:
        if bot:
            bot.reset_conversation_state()  # Reset chatbot's internal state
        session.clear()  # Clear Flask session entirely for a fresh start
        return jsonify({'message': 'New conversation started'})
    except Exception as e:
        logger.error(f"Error starting new chat: {e}", exc_info=True)
        return jsonify({'error': 'Failed to start new conversation'}), 500

@app.route('/health')
def health_check():
    if bot is None:
        return jsonify({
            'status': 'unhealthy', 
            'message': 'Chatbot system failed to initialize',
            'session_config': {
                'type': app.config.get('SESSION_TYPE', 'unknown'),
                'directory': app.config.get('SESSION_FILE_DIR', 'unknown')
            }
        }), 500
        
        
    
    # Check if session directory exists and is accessible
    session_dir = app.config.get('SESSION_FILE_DIR')
    session_dir_exists = os.path.exists(session_dir)
    session_dir_writable = os.access(session_dir, os.W_OK) if session_dir_exists else False
    
    return jsonify({
        'status': 'healthy' if session_dir_exists and session_dir_writable else 'warning',
        'message': 'Mental Health Chatbot is running and initialized',
        'session_status': {
            'directory_exists': session_dir_exists,
            'directory_writable': session_dir_writable,
            'directory_path': session_dir
        },
        'chatbot_ready': bot is not None
    })

if __name__ == '__main__':
    # Verify session directory before starting
    session_dir = app.config['SESSION_FILE_DIR']
    if not os.path.exists(session_dir):
        logger.warning(f"Session directory does not exist: {session_dir}")
        logger.info("Creating session directory...")
        try:
            os.makedirs(session_dir, exist_ok=True)
            logger.info(f"Successfully created session directory: {session_dir}")
        except Exception as e:
            logger.error(f"Failed to create session directory: {e}")
            print(f"ERROR: Could not create session directory '{session_dir}'. Please create it manually or check permissions.")
            print("You can create it manually with: mkdir .flask_session")
            exit(1)
    
    # Check if directory is writable
    if not os.access(session_dir, os.W_OK):
        logger.error(f"Session directory is not writable: {session_dir}")
        print(f"ERROR: Session directory '{session_dir}' is not writable. Please check permissions.")
        exit(1)
    
    logger.info(f"Starting Flask app with session directory: {session_dir}")
    print(f"🚀 Starting Mental Health Chatbot...")
    print(f"📱 Web interface: http://127.0.0.1:5000")
    print(f"🔧 Health check: http://127.0.0.1:5000/health")
    print(f"📊 Console test: python chatbot.py")
    print(f"📁 Session directory: {session_dir}")
    print("-" * 60)
    
    app.run(debug=True, host='127.0.0.1', port=5000)