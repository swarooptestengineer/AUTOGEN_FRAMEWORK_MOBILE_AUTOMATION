#!/usr/bin/env python3
"""
Simple AutoGen + DroidRun Mobile Testing Framework
A minimal working example to test basic functionality
"""

import asyncio
import os
from autogen import AssistantAgent, UserProxyAgent, GroupChat, GroupChatManager
from droidrun import AdbTools, DroidAgent
from llama_index.llms.google_genai import GoogleGenAI

# Configuration
GEMINI_API_KEY = "---------------"  # Replace with your actual API key


class SimpleMobileTestFramework:
    def __init__(self, gemini_api_key: str):
        self.gemini_api_key = gemini_api_key
        self.droid_tools = AdbTools()
        self.setup_agents()

    def setup_agents(self):
        """Initialize all AutoGen agents"""

        # Gemini LLM configuration
        gemini_config = {
            "config_list": [{
                "model": "gemini-2.0-flash-exp",
                "api_key": self.gemini_api_key,
                "api_type": "google"
            }],
            "temperature": 0.1
        }

        # Test Planner Agent - Generates test scenarios
        self.test_planner = AssistantAgent(
            name="TestPlanner",
            system_message="""You are a mobile test planning expert. When given a user request:
1. Analyze the intent and identify the app type
2. Break down the request into simple, actionable test steps
3. Return test steps as natural language commands that can be executed on Android
4. Keep steps simple and specific
5. Focus on one main workflow at a time

Example:
User: "Test opening settings and checking battery"
Your response: 
1. Open the Settings app
2. Navigate to Battery settings
3. Check current battery percentage
4. Report the battery level""",
            llm_config=gemini_config
        )

        # DroidRun Executor Agent - Executes tests on devices
        self.executor = AssistantAgent(
            name="DroidExecutor",
            system_message="""You are a mobile test execution expert using DroidRun.
When you receive test steps:
1. Execute each step using DroidRun on the connected Android device
2. Report success/failure for each step
3. Capture any relevant information (like battery level, app states, etc.)
4. If a step fails, try once more with a slightly different approach
5. Provide clear status updates

Always respond with:
- Step executed
- Result (Success/Failed)
- Any captured information
- Next action""",
            llm_config=gemini_config
        )

        # Reporter Agent - Summarizes results
        self.reporter = AssistantAgent(
            name="Reporter",
            system_message="""You are a test reporting specialist. When you receive test execution results:
1. Summarize the overall test outcome (Pass/Fail)
2. List what was successfully tested
3. Highlight any failures or issues
4. Provide actionable insights
5. Format the report clearly for both technical and non-technical stakeholders

Keep reports concise but informative.""",
            llm_config=gemini_config
        )

        # Orchestrator - Manages the workflow
        self.orchestrator = UserProxyAgent(
            name="Orchestrator",
            system_message="You coordinate the mobile testing workflow. Direct tasks to appropriate agents and ensure smooth execution.",
            human_input_mode="NEVER",
            max_consecutive_auto_reply=10,
            code_execution_config=False
        )

    async def execute_droidrun_command(self, command: str) -> dict:
        """Execute a single DroidRun command"""
        try:
            # Create Gemini LLM for DroidRun
            llm = GoogleGenAI(
                api_key=self.gemini_api_key,
                model="gemini-2.0-flash-exp"
            )

            # Create DroidRun agent
            agent = DroidAgent(
                goal=command,
                llm=llm,
                tools=self.droid_tools
            )

            # Execute the command
            print(f"🤖 Executing: {command}")
            result = await agent.run()

            return {
                "command": command,
                "success": result.get("success", False),
                "output": result.get("output", "No output"),
                "error": result.get("error", None)
            }

        except Exception as e:
            return {
                "command": command,
                "success": False,
                "output": "",
                "error": str(e)
            }

    def setup_group_chat(self):
        """Setup AutoGen group chat"""
        agents = [self.orchestrator, self.test_planner, self.executor, self.reporter]

        group_chat = GroupChat(
            agents=agents,
            messages=[],
            max_round=15,
            speaker_selection_method="round_robin"
        )

        return GroupChatManager(
            groupchat=group_chat,
            llm_config={
                "config_list": [{
                    "model": "gemini-2.0-flash-exp",
                    "api_key": self.gemini_api_key,
                    "api_type": "google"
                }],
                "temperature": 0.1
            }
        )

    async def run_test(self, user_request: str):
        """Main test execution function"""
        print(f"🚀 Starting test: {user_request}")
        print("=" * 50)

        # Step 1: Get test plan from Test Planner
        print("📋 Generating test plan...")
        chat_manager = self.setup_group_chat()

        # Start the conversation
        planning_result = self.orchestrator.initiate_chat(
            chat_manager,
            message=f"TestPlanner: Please create a test plan for this request: '{user_request}'"
        )

        # For this simple example, let's manually extract and execute steps
        # In a full implementation, this would be more sophisticated

        # Simple test steps for demonstration
        if "settings" in user_request.lower() and "battery" in user_request.lower():
            test_steps = [
                "Open the Settings app",
                "Navigate to Battery or Power settings",
                "Check the current battery percentage"
            ]
        elif "calculator" in user_request.lower():
            test_steps = [
                "Open the Calculator app",
                "Perform a simple calculation like 5 + 3",
                "Verify the result shows 8"
            ]
        else:
            test_steps = [
                f"Execute this request: {user_request}",
                "Report what happened on the screen"
            ]

        # Step 2: Execute each test step using DroidRun
        print("\n⚡ Executing test steps...")
        results = []

        for i, step in enumerate(test_steps, 1):
            print(f"\n📱 Step {i}: {step}")
            result = await self.execute_droidrun_command(step)
            results.append(result)

            if result["success"]:
                print(f"✅ Success: {result['output']}")
            else:
                print(f"❌ Failed: {result['error']}")

        # Step 3: Generate report
        print("\n📊 Generating report...")

        # Simple report generation
        passed_steps = sum(1 for r in results if r["success"])
        total_steps = len(results)

        print("\n" + "=" * 50)
        print("📋 TEST REPORT")
        print("=" * 50)
        print(f"Test Request: {user_request}")
        print(f"Total Steps: {total_steps}")
        print(f"Passed: {passed_steps}")
        print(f"Failed: {total_steps - passed_steps}")
        print(f"Success Rate: {(passed_steps / total_steps) * 100:.1f}%")

        print("\nStep Details:")
        for i, result in enumerate(results, 1):
            status = "✅ PASS" if result["success"] else "❌ FAIL"
            print(f"  {i}. {status} - {result['command']}")
            if result["output"]:
                print(f"     Output: {result['output']}")
            if result["error"]:
                print(f"     Error: {result['error']}")

        return results


async def main():
    """Main function to run the simple test framework"""

    # Check if API key is set
    if GEMINI_API_KEY == "YOUR_GEMINI_API_KEY":
        print("❌ Please set your GEMINI_API_KEY in the script")
        return

    # Initialize the framework
    print("🔧 Initializing Simple Mobile Test Framework...")
    framework = SimpleMobileTestFramework(GEMINI_API_KEY)

    # Test DroidRun connectivity
    print("📱 Testing DroidRun connectivity...")
    try:
        ping_result = await framework.execute_droidrun_command("Check if the device is responding")
        if ping_result["success"]:
            print("✅ DroidRun connection successful!")
        else:
            print("❌ DroidRun connection failed. Please check device connection and setup.")
            return
    except Exception as e:
        print(f"❌ DroidRun setup error: {e}")
        print("Please ensure:")
        print("1. Android device is connected and debugging enabled")
        print("2. DroidRun is properly installed: pip install droidrun")
        print("3. DroidRun setup completed: droidrun setup")
        return

    # Example test cases
    test_cases = [
        "Open settings and check battery level",
        "Open calculator and do a simple calculation",
        "Check the current time on the device"
    ]

    print("\n🎯 Available test cases:")
    for i, test in enumerate(test_cases, 1):
        print(f"  {i}. {test}")

    # Run a simple test
    print(f"\n🚀 Running test case 1...")
    await framework.run_test(test_cases[0])


if __name__ == "__main__":
    print("🤖 Simple AutoGen + DroidRun Mobile Testing Framework")
    print("=" * 60)

    # Run the main function
    asyncio.run(main())