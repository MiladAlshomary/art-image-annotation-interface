import streamlit as st
import time
import openai
import re
import json
from datetime import datetime
import os
import base64
from streamlit_annotation_tools import text_labeler

# Configure OpenAI API key
# Create a secrets.toml file in your .streamlit folder:
# OPENAI_API_KEY = "your_openai_api_key_here"
OPENAI_API_KEY = st.secrets.get("OPENAI_API_KEY")
FIREWORKAI_API_KEY = st.secrets.get("FIREWORKSAI-API-KEY")
journalist_prompt = st.secrets.get("JOURNALIST_PROMPT")
baseline_journalist_prompt = st.secrets.get("BASELINE_JOURNALIST_PROMPT")
baseline_prompt = st.secrets.get("BASELINE_PROMPT")

MODEL_CONFIGS = {
    "GPT-04-mini": {
        "model": "o4-mini-2025-04-16",
        "base_url": "https://api.openai.com/v1",
        "api_key": OPENAI_API_KEY,
        "prompt": baseline_prompt,
    },
    "Qwen 2.5": {
        "model": "accounts/fireworks/models/qwen2p5-vl-32b-instruct",
        "base_url": "https://api.fireworks.ai/inference/v1",
        "api_key": FIREWORKAI_API_KEY,
        "prompt": baseline_prompt,
    }
}

if not OPENAI_API_KEY:
    st.warning("OpenAI API key not found in Streamlit secrets. GPT models will not work.", icon="⚠️")


def _get_session_data_and_filename():
    """
    Prepares session data dictionary and a sanitized filename.
    Returns a tuple (filename, session_data_dict).
    Returns (None, None) if the session is not ready to be saved.
    """
    if not st.session_state.get("last_uploaded_filename") or not st.session_state.get("messages"):
        return None, None

    # Don't save if it's just the initial message or empty
    if len(st.session_state.messages) <= 1:
        return None, None

    # Sanitize filename from paper title
    file_name = st.session_state.last_uploaded_filename
    base_title = os.path.splitext(file_name)[0]
    sanitized_title = re.sub(r'[^\w\s-]', '', base_title).strip().replace(' ', '_')

    # Get current date for filename
    current_date_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # Create filename
    filename = f"{sanitized_title}_{current_date_str}.json"

    # Prepare data for JSON
    session_data = {
        "file_name": file_name,
        "file_context": st.session_state.get("file_context_string", ""), "user_summary": st.session_state.get("user_summary", ""),
        "api_config": st.session_state.selected_model_name,
        "date": datetime.now().isoformat(),
        "messages": st.session_state.messages,
        "annotations": st.session_state.get("annotations", [])
    }

    return filename, session_data

def save_session_to_json():
    """Saves the current chat session to a JSON file."""
    filename, session_data = _get_session_data_and_filename()
    if not filename or not session_data:
        return

    try:
        # Create a directory to store sessions if it doesn't exist
        sessions_dir = "sessions"
        if not os.path.exists(sessions_dir):
            os.makedirs(sessions_dir)

        # Save to file
        filepath = os.path.join(sessions_dir, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(session_data, f, indent=4, ensure_ascii=False)
        st.sidebar.info(f"Previous session saved to {filepath}")
    except Exception as e:
        st.sidebar.error(f"Failed to save session: {e}")

# Function to call OpenAI API
def call_openai_api(messages_for_api, selected_model_name):
    config = MODEL_CONFIGS[selected_model_name]
    #print(config)
    client = openai.OpenAI(base_url=config["base_url"], api_key=config["api_key"])
    #print(messages_for_api)
    completion = client.chat.completions.create(
        model=config["model"],
        messages=messages_for_api,
    )
    assistant_response = completion.choices[0].message.content
    return assistant_response


def loading_file_and_context():
    # Sidebar for model selection
    st.sidebar.title("🤖 LLM Selection")
    llm_options = list(MODEL_CONFIGS.keys())

    # Initialize model in session state if not present
    if "selected_model_name" not in st.session_state:
        st.session_state.selected_model_name = llm_options[0]

    # Get index of the currently selected model
    try:
        current_index = llm_options.index(st.session_state.selected_model_name)
    except ValueError:
        current_index = 0

    # Create the selectbox to get user's choice
    selected_model_name = st.sidebar.selectbox(
        "Choose a model to chat with:",
        options=llm_options,
        index=current_index,
    )
    # If the model is changed, save the session, clear the chat, and rerun
    if selected_model_name != st.session_state.selected_model_name:
        save_session_to_json()
        st.session_state.selected_model_name = selected_model_name
        st.session_state.messages = []
        st.session_state.conversation_summary = None
        st.rerun()

    # Sidebar for PDF upload
    st.sidebar.title("🖼️ Image Context")
    uploaded_file = st.sidebar.file_uploader("Upload your image here", type=["png", "jpg", "jpeg"])

    # Manage extracted introduction in session state
    if "file_context_string" not in st.session_state:
        st.session_state.file_context_string = None
    if "last_uploaded_filename" not in st.session_state:
        st.session_state.last_uploaded_filename = None
    if "image_file_bytes" not in st.session_state:
        st.session_state.image_file_bytes = None

    if uploaded_file is not None:
        if st.session_state.last_uploaded_filename != uploaded_file.name:
            # Save the previous session before starting a new one
            save_session_to_json()
            st.session_state.conversation_summary = None

            with st.spinner(f"Processing {uploaded_file.name}..."):
                # For an image, we don't extract text. We'll just set a placeholder context.
                st.session_state.file_context_string = f"Image file '{uploaded_file.name}' has been uploaded."
                st.session_state.image_file_bytes = uploaded_file.getvalue()
                st.session_state.last_uploaded_filename = uploaded_file.name
                st.sidebar.success("Image loaded successfully!")
                # Clear message history to start a new session for the new image
                st.session_state.messages = []
        
        if st.session_state.get("image_file_bytes"):
            st.image(
                st.session_state.image_file_bytes,
                caption=st.session_state.last_uploaded_filename,
                use_container_width=True
            )
                
    elif st.session_state.last_uploaded_filename is not None: # File was removed by user
        # Also save session when file is removed
        save_session_to_json()
        st.session_state.file_context_string = None
        st.session_state.last_uploaded_filename = None
        st.session_state.image_file_bytes = None
        st.session_state.messages = [{"role": "assistant", "content": "Please upload an image from the sidebar to start chatting."}]
        st.session_state.conversation_summary = None
        st.sidebar.info("Image context removed.")
        # Rerun to update the chat display immediately
        st.rerun()

    st.sidebar.divider()
    st.sidebar.title("📥 Download Session")

    filename, session_data = _get_session_data_and_filename()

    if filename and session_data:
        try:
            json_string = json.dumps(session_data, indent=4, ensure_ascii=False)
            st.sidebar.download_button(
                label="Download Chat History",
                data=json_string,
                file_name=filename,
                mime="application/json",
                help="Download the current chat session as a JSON file."
            )
        except Exception as e:
            st.sidebar.error(f"Could not prepare download: {e}")
            st.sidebar.download_button(label="Download Chat History", data="", disabled=True)
    else:
        st.sidebar.download_button(
            label="Download Chat History",
            data="",
            file_name="chat_history.json",
            mime="application/json",
            help="Upload an image and start a chat to download the session.",
            disabled=True
        )

    #st.sidebar.divider()
    #st.sidebar.title("📝 Summarize Conversation")

    # A summary can be generated if there is at least one user message
    user_messages_exist = any(m["role"] == "user" for m in st.session_state.get("messages", []))

st.write("LLM Science Explainers!")

loading_file_and_context()

# Initialize session state to store received text
if 'text_received' not in st.session_state:
    st.session_state.text_received = []

if "annotations" not in st.session_state:
    st.session_state["annotations"] = []

# Initialize chat history only if it doesn't exist (e.g., first app run).
# If a file is uploaded, messages might be cleared to [], so this won't re-initialize then.
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Please upload an image from the sidebar to start chatting."}]

# Display chat messages from history on app rerun
for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        content = message["content"]
        if isinstance(content, list):
            # For multipart content (like images), find and display the text part.
            text_part = next((part["text"] for part in content if part["type"] == "text"), None)
            if text_part:
                st.markdown(text_part)
        elif message["role"] == "assistant" and i > 0:
            # Use text_labeler for assistant messages and capture annotations
            # The key is unique for each message to avoid state conflicts
            annotations = text_labeler(text=content, key=f"labeler_{i}")
            if annotations:
                st.session_state.annotations.append({"message_index": i, "annotations": annotations})
        else:
            st.markdown(content)


# Accept user input only if a paper has been uploaded
if st.session_state.get("file_context_string"):
    if prompt := st.chat_input("Type your answer here..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        # Display user message in chat message container
        with st.chat_message("user"):
            st.markdown(prompt)

        # Display assistant response in chat message container
        with st.chat_message("assistant"):

            if st.session_state.get("selected_model_name"):
                try:
                    # Get config for selected model
                    selected_model_key = st.session_state.selected_model_name
                    config = MODEL_CONFIGS[selected_model_key]
                    api_messages_for_openai = []

                    api_messages_for_openai.append({
                        "role": "system",
                        "content": config["prompt"]
                    })
                    # The conversation history (including the initial context message with image) is sent.
                    for m in st.session_state.messages:
                        api_messages_for_openai.append({"role": m["role"], "content": m["content"]})

                    print(f"Calling API for user prompt with model: {selected_model_key}")
                    assistant_response = call_openai_api(api_messages_for_openai, selected_model_key)
                except Exception as e:
                    st.error(f"Error communicating with AI service: {e}")
                    assistant_response = "Sorry, I encountered an error with the AI service."
            else:
                assistant_response = "Please select a model from the sidebar."

            # Display the labeler immediately for a good user experience
            # The key is unique for each message to avoid state conflicts
            new_message_index = len(st.session_state.messages) + 1
            annotations = text_labeler(text=assistant_response, key=f"labeler_{new_message_index}")
            if annotations:
                st.session_state.annotations.append({"message_index": new_message_index, "annotations": annotations})

        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": assistant_response})
else:
    # Show a disabled chat input if no paper is uploaded
    st.chat_input("Upload an image to start chatting", disabled=True)
    # # Example of recording and playing back audio
    # st.write("Record your voice, and play the recorded audio:")
    # audio = mic_recorder(start_prompt="⏺️", stop_prompt="⏹️", key='recorder')
    # if audio:
    #     st.audio(audio['bytes'])

# If a file was uploaded and the chat is empty (new session for this file), trigger a default query.
if st.session_state.file_context_string and not st.session_state.messages:
    with st.chat_message("user"):
        st.markdown("Image uploaded, and lets start chatting!")
    
    # Construct the first user message with context and image
    text_content = "[FILE-NAME]\n{}\n[CONTEXT]\n{}".format(st.session_state.last_uploaded_filename, st.session_state.file_context_string)
    content = text_content
    if st.session_state.get("image_file_bytes"):
        base64_image = base64.b64encode(st.session_state.image_file_bytes).decode("utf-8")
        filename = st.session_state.last_uploaded_filename.lower()
        mime_type = "image/jpeg"
        if filename.endswith(".png"):
            mime_type = "image/png"
        
        content = [
            {"type": "text", "text": text_content},
            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{base64_image}"}}
        ]
    
    # This first message provides the context for the rest of the conversation.
    # We add it to the session state so it's part of the history.
    first_user_message = {"role": "user", "content": content}
    st.session_state.messages.append(first_user_message)