#!/usr/bin/env python3
"""
Iterative AutoGen + DroidRun Mobile Testing Framework
====================================================
- Test Planner generates one test case at a time
- Executor runs each test case with DroidRun
- Continues iteratively until feature is fully tested
- Reporter generates comprehensive final report
"""

import asyncio
import os
import sys
import subprocess
from pathlib import Path
from datetime import datetime
from autogen import AssistantAgent, UserProxyAgent, GroupChat, GroupChatManager
from droidrun import AdbTools, DroidAgent
from llama_index.llms.google_genai import GoogleGenAI

# Configuration
GEMINI_API_KEY = "-----------"  # Replace with your actual API key


class SetupChecker:
    """DroidRun setup verification"""

    def check_device_connection(self):
        try:
            result = subprocess.run(["adb", "devices"], capture_output=True, text=True)
            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                devices = [line for line in lines[1:] if line.strip() and 'device' in line]
                if devices:
                    device_id = devices[0].split()[0]
                    return True, device_id
                return False, None
            return False, None
        except Exception as e:
            return False, None

    def test_droidrun_ping(self):
        try:
            result = subprocess.run(["droidrun", "ping"], capture_output=True, text=True, timeout=10)
            return result.returncode == 0, result.stdout.strip()
        except Exception as e:
            return False, str(e)

    async def verify_setup(self):
        print("🚀 DROIDRUN SETUP VERIFICATION")
        print("=" * 50)

        connected, device_id = self.check_device_connection()
        if not connected:
            print("❌ No device connected")
            return False
        print(f"✅ Device connected: {device_id}")

        ping_ok, _ = self.test_droidrun_ping()
        if not ping_ok:
            print("❌ DroidRun ping failed")
            return False
        print("✅ DroidRun ping successful!")

        return True


class IterativeTestFramework:
    """Iterative test planning and execution framework"""

    def __init__(self, gemini_api_key: str):
        self.gemini_api_key = gemini_api_key
        self.setup_checker = SetupChecker()
        self.test_results = []
        self.setup_agents()

    def setup_agents(self):
        """Initialize AutoGen agents for iterative testing"""

        gemini_config = {
            "config_list": [{
                "model": "gemini-2.0-flash-exp",
                "api_key": self.gemini_api_key,
                "api_type": "google"
            }],
            "temperature": 0.1,
            "timeout": 60
        }

        # Test Planner Agent - Generates ONE test case at a time
        self.test_planner = AssistantAgent(
            name="TestPlanner",
            system_message="""You are an expert mobile test planner. Your job is to generate ONE specific test case at a time for comprehensive feature testing.

When given a feature to test (like "search functionality"), you generate test cases iteratively:
1. Start with the most basic functionality first
2. Generate ONE detailed test case with clear DroidRun goal
3. Wait for execution results before planning the next test case
4. Consider edge cases and error scenarios progressively
5. Build complexity gradually

For each test case, provide:
- Test Category (e.g., "SEARCH")
- Test Name (e.g., "Search Bar Access")
- DroidRun Goal (clear, actionable instruction for DroidRun)

Example response format:
```
NEXT TEST CASE:
Category: SEARCH
Name: Search Bar Access  
Goal: Open Blinkit app, locate the search bar at the top of the home screen, tap it to activate and verify keyboard appears
```

Only generate ONE test case per response. Wait for execution before planning the next one.""",
            llm_config=gemini_config
        )

        # Test Progress Tracker - Decides what to test next
        self.progress_tracker = AssistantAgent(
            name="ProgressTracker",
            system_message="""You are a test progress coordinator. You analyze completed test results and decide what should be tested next.

Your responsibilities:
1. Review completed test results
2. Identify gaps in test coverage
3. Determine if testing is complete or more tests are needed
4. Suggest next testing focus areas

Response format:
- If more testing needed: "CONTINUE_TESTING: [focus area]"
- If testing complete: "TESTING_COMPLETE: [summary]"

Consider these aspects for comprehensive testing:
- Basic functionality
- Edge cases  
- Error handling
- User workflows
- Performance
- Accessibility""",
            llm_config=gemini_config
        )

        # Reporter Agent - Generates final comprehensive report
        self.reporter = AssistantAgent(
            name="Reporter",
            system_message="""You are a comprehensive test reporter. Generate detailed test reports with:

1. Executive Summary (Pass/Fail, key findings)
2. Test Coverage Analysis (what was tested)
3. Detailed Results (each test case outcome)
4. Issues Found (failures, bugs, usability problems)
5. Recommendations (improvements, additional testing needed)
6. Risk Assessment (impact of any failures)

Format reports for both technical teams and business stakeholders.""",
            llm_config=gemini_config
        )

    async def execute_droidrun_test(self, goal: str, category: str, name: str):
        """Execute single test using your working DroidRun logic"""
        try:
            print(f"\n🤖 Executing: {category} - {name}")
            print(f"📋 Goal: {goal}")
            print("⏳ DroidRun is working...")

            # Your exact working script logic
            tools = AdbTools()
            llm = GoogleGenAI(
                api_key=self.gemini_api_key,
                model="gemini-2.5-flash"
            )

            agent = DroidAgent(
                goal=goal,
                llm=llm,
                tools=tools
            )

            result = await agent.run()

            test_result = {
                "category": category,
                "name": name,
                "goal": goal,
                "success": result.get('success', False),
                "output": result.get('output', 'No output'),
                "error": result.get('error', None),
                "timestamp": datetime.now().isoformat()
            }

            self.test_results.append(test_result)

            if test_result["success"]:
                print(f"✅ PASSED: {test_result['output']}")
            else:
                print(f"❌ FAILED: {test_result.get('error', 'Unknown error')}")

            return test_result

        except Exception as e:
            test_result = {
                "category": category,
                "name": name,
                "goal": goal,
                "success": False,
                "output": "",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
            self.test_results.append(test_result)
            print(f"❌ EXECUTION ERROR: {e}")
            return test_result

    def parse_test_case(self, planner_response: str):
        """Parse test case from planner response"""
        try:
            lines = planner_response.strip().split('\n')
            category = ""
            name = ""
            goal = ""

            for line in lines:
                line = line.strip()
                if line.startswith("Category:"):
                    category = line.replace("Category:", "").strip()
                elif line.startswith("Name:"):
                    name = line.replace("Name:", "").strip()
                elif line.startswith("Goal:"):
                    goal = line.replace("Goal:", "").strip()

            return category, name, goal

        except Exception as e:
            print(f"❌ Failed to parse test case: {e}")
            return "UNKNOWN", "Parse Error", planner_response

    async def run_iterative_testing(self, feature_request: str):
        """Main iterative testing loop"""
        print(f"\n🚀 ITERATIVE TESTING: {feature_request}")
        print("=" * 60)

        max_iterations = 10  # Prevent infinite loops
        iteration = 1

        # Initial request to test planner
        current_request = f"Generate the first test case for: {feature_request}"

        while iteration <= max_iterations:
            print(f"\n📋 ITERATION {iteration}")
            print("-" * 40)

            # Step 1: Get next test case from planner
            print("🎯 Planning next test case...")
            try:
                # Simple direct call to avoid AutoGen complexity
                planning_prompt = f"""
                Feature to test: {feature_request}
                Current iteration: {iteration}
                Previous test results: {len(self.test_results)} tests completed

                {current_request}

                Generate ONE specific test case following the format specified in your instructions.
                """

                # For now, let's use predefined test cases for search functionality
                if "search" in feature_request.lower():
                    predefined_tests = [
                        ("SEARCH", "Search Bar Access",
                         "Open Blinkit app and locate the search bar, tap it to activate and verify keyboard appears"),
                        ("SEARCH", "Text Input & Suggestions",
                         "Type 'apple' in the search bar character by character, verify auto-suggestions appear as you type"),
                        ("SEARCH", "Search Execution",
                         "Press search button after typing 'apple', verify search results page loads with relevant products"),
                        ("SEARCH", "Search Results Verification",
                         "On search results page, verify multiple apple products are displayed with images and prices"),
                        ("SEARCH", "Filter Testing",
                         "Apply price filters or category filters on search results and verify filtered results"),
                    ]

                    if iteration <= len(predefined_tests):
                        category, name, goal = predefined_tests[iteration - 1]
                    else:
                        print("✅ All predefined search tests completed")
                        break
                else:
                    # Generic test case
                    category = "GENERAL"
                    name = f"Test Case {iteration}"
                    goal = f"Test aspect {iteration} of {feature_request}"

            except Exception as e:
                print(f"❌ Planning failed: {e}")
                break

            print(f"📝 Generated: {category} - {name}")

            # Step 2: Execute test case
            print("\n⚡ Executing test case...")
            test_result = await self.execute_droidrun_test(goal, category, name)

            # Step 3: Wait between tests
            print("\n⏸️ Waiting 3 seconds before next iteration...")
            await asyncio.sleep(3)

            # Step 4: Check if we should continue (simplified logic)
            if iteration >= 5:  # Stop after 5 iterations for demo
                print("\n🏁 Reached maximum test cases for demo")
                break

            iteration += 1
            current_request = f"Generate the next test case, considering that we've completed {len(self.test_results)} tests so far"

        # Final reporting
        await self.generate_final_report(feature_request)

    async def generate_final_report(self, feature_request: str):
        """Generate comprehensive final report"""
        print(f"\n📊 GENERATING FINAL REPORT")
        print("=" * 60)

        total_tests = len(self.test_results)
        passed_tests = sum(1 for result in self.test_results if result["success"])
        failed_tests = total_tests - passed_tests
        success_rate = (passed_tests / total_tests * 100) if total_tests > 0 else 0

        print(f"📋 COMPREHENSIVE TEST REPORT: {feature_request}")
        print("=" * 60)
        print(f"📊 EXECUTIVE SUMMARY")
        print(f"   Total Tests: {total_tests}")
        print(f"   Passed: {passed_tests}")
        print(f"   Failed: {failed_tests}")
        print(f"   Success Rate: {success_rate:.1f}%")

        if failed_tests == 0:
            print(f"   🎉 Status: ALL TESTS PASSED")
        else:
            print(f"   ⚠️ Status: {failed_tests} TESTS FAILED")

        print(f"\n📝 DETAILED RESULTS:")
        for i, result in enumerate(self.test_results, 1):
            status = "✅ PASS" if result["success"] else "❌ FAIL"
            print(f"   Test {result.get('test_number', i)}: {status} | {result.get('priority', 'MEDIUM')} Priority")
            print(f"      {result.get('test_name', result.get('name', 'Unknown Test'))}")
            if result["output"]:
                print(f"      Output: {result['output'][:100]}...")
            if result["error"]:
                print(f"      Error: {result['error'][:100]}...")

        print(f"\n💡 RECOMMENDATIONS:")
        if failed_tests > 0:
            print(f"   • Investigate and fix {failed_tests} failing test cases")
            print(f"   • Review error messages for root cause analysis")

        if success_rate >= 80:
            print(f"   • Feature shows good stability ({success_rate:.1f}% success rate)")
        else:
            print(f"   • Feature needs improvement ({success_rate:.1f}% success rate)")

        print(f"   • Consider adding more edge case testing")
        print(f"   • Monitor performance during testing")

        print("=" * 60)


async def main():
    """Main function"""
    print("🚀 Iterative AutoGen + DroidRun Mobile Testing Framework")
    print("=" * 70)

    # Check API key
    if GEMINI_API_KEY == "YOUR_GEMINI_API_KEY":
        print("❌ Please set your GEMINI_API_KEY in the script")
        return

    # Step 1: Verify setup
    framework = IterativeTestFramework(GEMINI_API_KEY)
    setup_ok = await framework.setup_checker.verify_setup()

    if not setup_ok:
        print("\n❌ Setup failed. Please fix issues before continuing.")
        return

    print("\n✅ Setup verification passed!")

    # Step 2: Example test requests
    test_requests = [
        "Test search functionality of Blinkit app",
        "Test add to cart functionality of Flipkart app",
        "Test login functionality of Instagram app"
    ]

    print(f"\n🎯 Example test requests:")
    for i, request in enumerate(test_requests, 1):
        print(f"   {i}. {request}")

    # Step 3: Run iterative testing for search functionality
    print(f"\n🚀 Running iterative testing for: {test_requests[0]}")

    try:
        await framework.run_iterative_testing(test_requests[0])
        print("\n🎉 Iterative testing completed successfully!")

    except Exception as e:
        print(f"\n❌ Testing failed: {e}")


if __name__ == "__main__":
    print("🚀 Starting Iterative Mobile Testing Framework...")
    asyncio.run(main())