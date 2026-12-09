from ollama import chat

# Select The Local LLM
Model = "llama3.2:1b"

# Define prompts
prompts = [
    "Explain recursion",

    "Explain recursion in python in 3 simple points",

    """ You are experienced python teacher.
    Explain recursion for beginner.
    give one simple example.""",

    """ Convert programming languages to uppercase.
    Example 1:
    Input: python
    Output: PYTHON

    Example 2:
    Input: java
    Output: JAVA

    Input: javascript
    Output:"""
]

# Execute every prompt 
for index, prompt in enumerate(prompts, start=1):
    print("_"*30)
    print("Prompt Number :", index)
    print("Input Prompt :", prompt)

    response = chat(
        model = Model,
        messages = [
            {
                "role" : "user",
                "content" : prompt
            }
        ]
    )

    print("\nResponse from LLM is :")
    print(response.message.content)