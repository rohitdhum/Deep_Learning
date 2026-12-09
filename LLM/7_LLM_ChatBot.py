from ollama import chat

messages = [
   {
       "role" : "system",
       "content" : "You are a Python Programming Teacher"
   } 
]

print("MArvellous Python Tutor")
print("Type exit to stop")

while True:
    # Accept user input
    print("-"*40)
    question = input("\nYou :").strip()

    # Stop chat bot
    if question.lower() == "exit":
        print("Thank You For Using Marvellous Bot")
        break

    # Ignore Empty line
    if not question:
        continue

    messages.append(
        {
            "role" : "user",
            "content" : question
        }
    )

    response = chat(
        model = "llama3.2:1b",
        messages = messages
    )

    answer = response.message.content

    print("\nMarvellous AI :", answer)

    messages.append(
        {
            "role" : "assistant",
            "content" : answer
        }
    )