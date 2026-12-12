
import random

def chatbot_response(user_input):
    user_input = user_input.lower().strip()

    if "hello" in user_input or "hi" in user_input:
        return "Hello! Welcome. How can I help you?"

    elif "how are you" in user_input:
        return "I'm doing great! Thanks for asking."

    elif "your name" in user_input:
        return "I'm a simple rule-based chatbot."

    elif "your creator" in user_input:
        return "I was created as a CODSOFT internship project."

    elif "help" in user_input:
        return "Sure! Ask me anything related to my predefined responses."

    elif "time" in user_input:
        from datetime import datetime
        return "Current time: " + datetime.now().strftime("%H:%M:%S")

    elif "thank" in user_input:
        return "You're welcome! Happy to help."

    elif "bye" in user_input or "exit" in user_input:
        return "Goodbye! Have a great day."

    else:
        return "Sorry, I don't understand that. Can you ask something else?"


print("================================")
print("       CODSOFT CHATBOT")
print("================================")
print("Bot: Hello! I am your chatbot.")
print("Bot: Type 'bye' to exit.")

while True:
    user = input("\nYou: ")
    response = chatbot_response(user)
    print("Bot:", response)

    if "bye" in user.lower() or "exit" in user.lower():
        break
