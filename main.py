
import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM

# Load environment variables
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

# Configure Gemini
llm = LLM(
    model="gemini/gemini-3.5-flash-lite",
    api_key=api_key,
    temperature=0.7
)

# 1. Researcher Agent
researcher = Agent(
    role="Researcher",
    goal="Research the given topic and identify important information",
    backstory="You are an expert research analyst who provides accurate key points.",
    llm=llm,
    verbose=True
)

# 2. Writer Agent
writer = Agent(
    role="Report Writer",
    goal="Create a well-structured research report",
    backstory="You are a professional writer who creates clear research reports.",
    llm=llm,
    verbose=True
)

# 3. Reviewer Agent
reviewer = Agent(
    role="Report Reviewer",
    goal="Review and improve the final research report",
    backstory="You are an expert editor who improves grammar, clarity and quality.",
    llm=llm,
    verbose=True
)

# Get topic from user
topic = input("Enter your research topic: ")

# Research Task
research_task = Task(
    description="Research the topic: {topic}. Provide important facts, key points and applications.",
    expected_output="Detailed research findings with key points and applications.",
    agent=researcher
)

# Writing Task
writing_task = Task(
    description="Using the research findings, write a report about {topic}. Include introduction, key points, applications and conclusion.",
    expected_output="A structured research report.",
    agent=writer,
    context=[research_task]
)

# Review Task
review_task = Task(
    description="Review the report about {topic}. Correct grammar, improve clarity and produce the final report.",
    expected_output="A polished final research report.",
    agent=reviewer,
    context=[writing_task]
)

# Create Crew
crew = Crew(
    agents=[researcher, writer, reviewer],
    tasks=[research_task, writing_task, review_task],
    process=Process.sequential,
    verbose=True
)

# Execute Crew
print("\nStarting AI Research Assistant...\n")

result = crew.kickoff(inputs={"topic": topic})

# Display final report
print("\n========== FINAL RESEARCH REPORT ==========\n")
print(result)

# Save report
os.makedirs("reports", exist_ok=True)

with open(f"reports/{topic.replace(' ', '_')}_report.txt", "w", encoding="utf-8") as file:
    file.write(str(result))

print("\nReport saved successfully inside the reports folder!")
