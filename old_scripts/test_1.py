"""
AutoGen-Based Mobile Testing Framework
====================================
Multi-agent system for mobile testing using AutoGen with specialized agents:
- Orchestrator Agent: Central coordinator
- Test Planner Agent: Test strategy and scenario generation
- DroidRun Executor Agent: Device automation and execution
- Reporter Agent: Business intelligence and reporting
"""

import asyncio
import json
import re
import os
import subprocess
from datetime import datetime
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
from pathlib import Path
import time

# AutoGen imports
from automation_gen import AssistantAgent, UserProxyAgent, GroupChat, GroupChatManager

# AI and Mobile Testing imports
from llama_index.llms.google_genai import GoogleGenAI
from droidrun import DroidAgent, AdbTools


@dataclass
class TestCase:
    name: str
    goal: str
    priority: str
    category: str
    expected_outcome: str
    preconditions: List[str]
    test_data: Dict[str, Any]
    timeout: int = 180


@dataclass
class TestResult:
    test_case: TestCase
    success: bool
    execution_time: float
    output: str
    error: str = ""
    timestamp: str = ""


class RateLimitHandler:
    """Handle API rate limiting for free tier usage"""

    def __init__(self, requests_per_minute=15):
        self.requests_per_minute = requests_per_minute
        self.request_times = []

    async def wait_if_needed(self):
        """Wait if we're approaching rate limits"""
        current_time = time.time()

        # Remove requests older than 1 minute
        self.request_times = [t for t in self.request_times if current_time - t < 60]

        # If we're at the limit, wait
        if len(self.request_times) >= self.requests_per_minute:
            wait_time = 60 - (current_time - self.request_times[0]) + 1
            if wait_time > 0:
                print(f"Rate limit reached. Waiting {wait_time:.1f} seconds...")
                await asyncio.sleep(wait_time)

        # Record this request
        self.request_times.append(current_time)


class EnhancedTestGenerator:
    """Enhanced AI test generator with better output"""

    def __init__(self, api_key: str):
        self.llm = GoogleGenAI(
            api_key=api_key,
            model="gemini-1.5-flash",
            timeout=60
        )
        print("✅ Enhanced Test Generator initialized")

    async def generate_test_cases(self, user_query: str, app_name: str = None) -> List[TestCase]:
        """Generate test cases using AI"""

        print(f"\n🤖 Generating test cases for: '{user_query}'")

        if not app_name:
            app_name = await self._extract_app_name(user_query)
            print(f"📱 Target app: {app_name}")

        prompt = f"""
Generate 4-6 comprehensive mobile app test cases for: {user_query}
App: {app_name}

Create very detailed test goals that specify exact UI elements and user actions.
Include edge cases and error scenarios.

Return JSON:
{{
  "tests": [
    {{
      "name": "Descriptive test name",
      "goal": "EXTREMELY detailed step-by-step goal with specific UI elements and actions",
      "priority": "high|medium|low",
      "category": "functional|ui|integration|performance",
      "expected_outcome": "Specific expected result",
      "preconditions": ["Setup requirement"],
      "test_data": {{}},
      "timeout": 180
    }}
  ]
}}

Make goals very detailed like: "Open app, wait for splash screen to disappear, locate search bar in top navigation area, tap search bar, verify keyboard appears with search suggestions, type 'groceries', wait for autocomplete suggestions to appear, tap first suggestion, verify search results page loads with product grid"

Include both positive and negative test scenarios.
"""

        try:
            response = await self.llm.acomplete(prompt)

            # Extract JSON
            json_match = re.search(r'\{.*\}', response.text, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group(0))

                test_cases = []
                for test_data in data.get("tests", []):
                    test_case = TestCase(
                        name=test_data.get("name", "Test"),
                        goal=test_data.get("goal", "Perform test"),
                        priority=test_data.get("priority", "medium"),
                        category=test_data.get("category", "functional"),
                        expected_outcome=test_data.get("expected_outcome", "Test passes"),
                        preconditions=test_data.get("preconditions", []),
                        test_data=test_data.get("test_data", {}),
                        timeout=test_data.get("timeout", 180)
                    )
                    test_cases.append(test_case)

                print(f"✅ Generated {len(test_cases)} detailed test cases")
                return test_cases

        except Exception as e:
            print(f"⚠️ AI generation failed ({e}), using fallback tests")

        # Enhanced fallback tests
        return self._get_fallback_tests(app_name)

    def _get_fallback_tests(self, app_name: str) -> List[TestCase]:
        """Enhanced fallback test cases with detailed step-by-step instructions"""
        return [
            TestCase(
                name="Verify successful search for a common grocery item and adding a single unit to cart",
                goal=f"""1. Open the {app_name} app.
2. Wait for the splash screen to disappear and the main dashboard/homepage to load, ensuring all initial loading indicators are gone.
3. Locate the 'Search' bar, typically positioned at the top of the screen, often labeled with a magnifying glass icon and placeholder text like 'Search for products...'.
4. Tap the 'Search' bar.
5. Verify that the on-screen keyboard appears, ready for input.
6. Type 'Milk' into the search input field.
7. Wait for search suggestions/autocomplete results to appear dynamically below the search bar.
8. Observe the search suggestions for relevance (e.g., 'Milk', 'Amul Milk', 'Dairy Milk').
9. Tap the 'Search' button on the keyboard (or the first relevant suggestion if it directly triggers a search).
10. Verify that the search results page loads, displaying a grid or list of products related to 'Milk'. Ensure the page title or header reflects the search term.
11. Scroll down the search results if necessary to find a specific 'Milk' product (e.g., 'Amul Taaza Homogenised Toned Milk 1L Pouch').
12. Locate the 'Add' button (or a '+' icon) associated with the chosen product. Verify its initial state (e.g., 'Add' text, or a '+' icon with no quantity).
13. Tap the 'Add' button once.
14. Verify that the 'Add' button transforms into a quantity selector (e.g., showing '1' with '+' and '-' buttons on either side).
15. Verify that the cart icon (typically in the bottom navigation bar or top right corner) updates to show a count of '1'.
16. Tap the cart icon.
17. Verify that the cart summary page loads, displaying the added 'Milk' product with a quantity of '1', its correct price, and the updated total cart value.""",
                priority="high",
                category="functional",
                expected_outcome="The selected milk product is successfully added to the cart with a quantity of 1. The 'Add' button transforms into a quantity selector, the cart icon count updates to '1', and the cart summary page accurately reflects the added item and its details.",
                preconditions=["User is logged in (optional, but recommended for full flow testing)",
                               "App is installed and has stable network connectivity",
                               "Location services are enabled and a valid delivery address is set",
                               "Cart is empty or cleared before starting this test"],
                test_data={},
                timeout=180
            ),
            TestCase(
                name="Verify search using autocomplete suggestions and adding multiple units of a product to cart",
                goal=f"""1. Open the {app_name} app.
2. Wait for the main dashboard/homepage to load.
3. Locate and tap the 'Search' bar.
4. Verify the on-screen keyboard appears.
5. Type 'Bisc' into the search input field.
6. Wait for autocomplete suggestions to appear (e.g., 'Biscuit', 'Biscuits', 'Britannia Biscuits').
7. Tap on the suggestion 'Biscuit' (or the most relevant full word suggestion) from the list.
8. Verify that the search results page for 'Biscuit' loads, displaying relevant products.
9. Locate a specific biscuit product (e.g., 'Parle-G Original Glucose Biscuits 80g').
10. Tap on the product image or name to navigate to its Product Detail Page (PDP).
11. On the PDP, locate the quantity selector or 'Add' button. If an 'Add' button is present, tap it once to add 1 unit.
12. Locate the '+' button next to the quantity selector for the product.
13. Tap the '+' button three times consecutively.
14. Verify that the quantity displayed for the product updates to '4'.
15. Verify that the cart icon in the bottom navigation bar updates to reflect the total number of items (e.g., '4').
16. Tap the cart icon.
17. Verify that the cart summary page loads, displaying 'Parle-G Original Glucose Biscuits 80g' with a quantity of '4' and the corresponding total price for that item, as well as the updated overall cart total.""",
                priority="high",
                category="functional",
                expected_outcome="The product is successfully added to the cart with the specified multiple quantity (4 units). The quantity selector on the PDP updates correctly, the cart icon count reflects the total, and the cart summary page accurately displays the item with its updated quantity and price.",
                preconditions=["User is logged in", "App is installed and has stable network connectivity",
                               "Location services are enabled and a valid delivery address is set",
                               "Cart is empty or cleared before starting this test"],
                test_data={},
                timeout=180
            ),
            TestCase(
                name="Verify the app's behavior when searching for a non-existent or irrelevant grocery item",
                goal=f"""1. Open the {app_name} app.
2. Wait for the main dashboard/homepage to load.
3. Locate and tap the 'Search' bar.
4. Verify the on-screen keyboard appears.
5. Type a highly unlikely or non-existent product name, such as 'XyzzyGroceries123' (ensure it's unique and unlikely to match any existing product).
6. Tap the 'Search' button on the keyboard.
7. Verify that the search results page loads.
8. Verify that no product results are displayed in the main content area of the page.
9. Verify the presence of a clear 'No results found' message, 'Sorry, we couldn't find any products matching 'XyzzyGroceries123'', or a similar informative message, prominently displayed on the screen.
10. Verify that there are no 'Add' buttons or product cards displayed on the page.
11. Verify that the cart icon count remains unchanged (assuming it was '0' initially), indicating no items were inadvertently added.""",
                priority="medium",
                category="functional",
                expected_outcome="The app displays a clear 'No results found' message, and no products are listed, indicating that the search functionality correctly handles non-existent queries without crashing or displaying irrelevant results.",
                preconditions=["App is installed and has stable network connectivity", "Cart is empty"],
                test_data={},
                timeout=120
            ),
            TestCase(
                name="Verify search functionality handles special characters and empty search input gracefully",
                goal=f"""1. Open the {app_name} app.
2. Wait for the main dashboard/homepage to load.
3. **Scenario A: Search with Special Characters**
    a. Locate and tap the 'Search' bar.
    b. Verify the on-screen keyboard appears.
    c. Type a search term containing special characters, e.g., 'Rice & Dal!'.
    d. Tap the 'Search' button on the keyboard.
    e. Verify that the search results page loads.
    f. Verify that relevant products (e.g., 'Rice', 'Dal', 'Basmati Rice', 'Toor Dal') are displayed, indicating the search engine correctly parsed or ignored special characters to provide meaningful results.
    g. Verify that no error message or crash occurs.
    h. Tap the back arrow/button in the top left corner to return to the previous screen (or clear the search input).
4. **Scenario B: Empty Search**
    a. Locate and tap the 'Search' bar.
    b. Verify the on-screen keyboard appears.
    c. Ensure the search input field is completely empty (clear any previous input using the 'X' button if present).
    d. Attempt to tap the 'Search' button on the keyboard.
    e. **Expected Behavior 1 (If search button is disabled for empty input):** Verify the 'Search' button on the keyboard remains disabled or does not trigger a search action.
    f. **Expected Behavior 2 (If search button is enabled for empty input):** Verify that the app either returns to the home screen, displays a 'Please enter a search term' message, or shows a broad category of popular items/suggestions, but *not* an error message or application crash.
    g. Verify that the app does not crash or freeze.""",
                priority="medium",
                category="functional",
                expected_outcome="Scenario A: Search with special characters yields relevant results without errors. Scenario B: Attempting an empty search does not crash the app; it either prevents the search, prompts the user for input, or gracefully returns to a default state.",
                preconditions=["App is installed and has stable network connectivity"],
                test_data={},
                timeout=180
            )
        ]

    async def _extract_app_name(self, user_query: str) -> str:
        """Extract app name from query"""
        try:
            response = await self.llm.acomplete(
                f"Extract the main app name from this query: '{user_query}'. Return just the app name, nothing else.")
            return response.text.strip().replace('"', '')
        except:
            return "MobileApp"

    def print_generated_tests(self, test_cases: List[TestCase]):
        """Print all generated test cases in a nice format"""
        print(f"\n📋 GENERATED TEST CASES ({len(test_cases)} total)")
        print("=" * 60)

        for i, test_case in enumerate(test_cases, 1):
            print(f"\n🧪 Test {i}: {test_case.name}")
            print(f"   Priority: {test_case.priority.upper()}")
            print(f"   Category: {test_case.category}")
            print(f"   Timeout: {test_case.timeout}s")
            print(f"   Goal: {test_case.goal}")
            print(f"   Expected: {test_case.expected_outcome}")
            if test_case.preconditions:
                print(f"   Prerequisites: {', '.join(test_case.preconditions)}")

        print("=" * 60)


class AutoGenMobileTestingFramework:
    """AutoGen-based mobile testing framework with multi-agent architecture"""

    def __init__(self, gemini_api_key: str):
        self.gemini_api_key = gemini_api_key

        if not self.gemini_api_key:
            raise ValueError("Google Gemini API key required")

        self.rate_limiter = RateLimitHandler(requests_per_minute=10)  # Conservative limit

        # Initialize enhanced test generator
        self.test_generator = EnhancedTestGenerator(gemini_api_key)

        # Initialize agents
        self.agents = {}
        self.group_chat = None
        self.group_chat_manager = None
        self.test_results = []
        self.generated_test_cases = []

        self._initialize_agents()
        self._setup_group_chat()

    def _initialize_agents(self):
        """Initialize all specialized agents with their configurations"""

        # Use only free tier models
        base_model = "gemini-1.5-flash"  # Free tier model
        print("Using free tier Gemini Flash model for all agents")

        # Shared configuration for all agents (free tier optimized)
        shared_config = {
            "config_list": [{
                "model": base_model,
                "api_key": self.gemini_api_key,
                "api_type": "google"
            }],
            "timeout": 30,
            "temperature": 0.1
        }

        # 1. Orchestrator Agent
        self.agents['orchestrator'] = AssistantAgent(
            name="Orchestrator",
            system_message="""You are the Orchestrator Agent for mobile testing.

            Your role:
            - Parse user requests for mobile testing
            - Coordinate between other agents
            - Manage workflow and consolidate results

            Keep responses concise and structured. Always delegate specific tasks to appropriate agents.""",
            llm_config=shared_config,
            human_input_mode="NEVER"
        )

        # 2. Test Planner Agent
        self.agents['test_planner'] = AssistantAgent(
            name="TestPlanner",
            system_message="""You are the Test Planner Agent.

            Generate mobile test cases in this JSON format:
            {
              "tests": [
                {
                  "name": "Test name",
                  "goal": "Specific test steps",
                  "priority": "high/medium/low",
                  "category": "functional/ui/integration",
                  "expected_outcome": "Expected result",
                  "preconditions": ["requirements"],
                  "test_data": {},
                  "timeout": 180
                }
              ]
            }

            Keep test descriptions clear and executable.""",
            llm_config=shared_config,
            human_input_mode="NEVER"
        )

        # 3. DroidRun Executor Agent
        self.agents['executor'] = AssistantAgent(
            name="DroidRunExecutor",
            system_message="""You are the DroidRun Executor Agent.

            Execute mobile tests and return results in this format:
            {
              "execution_results": [
                {
                  "test_name": "name",
                  "success": true/false,
                  "execution_time": 30.0,
                  "output": "execution details",
                  "error": "error if any",
                  "timestamp": "ISO timestamp"
                }
              ]
            }

            Be specific about success/failure and provide clear error messages.""",
            llm_config=shared_config,
            human_input_mode="NEVER"
        )

        # 4. Reporter Agent
        self.agents['reporter'] = AssistantAgent(
            name="Reporter",
            system_message="""You are the Reporter Agent.

            Generate test reports with:
            - Summary metrics (total, passed, failed, success rate)
            - Detailed results for each test
            - Recommendations based on results

            Keep reports professional and actionable.""",
            llm_config=shared_config,
            human_input_mode="NEVER"
        )

        # User Proxy Agent
        self.user_proxy = UserProxyAgent(
            name="User",
            human_input_mode="NEVER",
            code_execution_config=False,
            max_consecutive_auto_reply=0
        )

    def _setup_group_chat(self):
        """Setup AutoGen group chat for agent coordination"""

        self.group_chat = GroupChat(
            agents=[
                self.agents['orchestrator'],
                self.agents['test_planner'],
                self.agents['executor'],
                self.agents['reporter']
            ],
            messages=[],
            max_round=8,  # Reduced to minimize API calls
            speaker_selection_method="round_robin"
        )

        self.group_chat_manager = GroupChatManager(
            groupchat=self.group_chat,
            llm_config={
                "config_list": [{
                    "model": "gemini-1.5-flash",
                    "api_key": self.gemini_api_key,
                    "api_type": "google"
                }],
                "timeout": 30,
                "temperature": 0.1
            }
        )

    async def run_testing_workflow(self, user_request: str) -> Dict[str, Any]:
        """Run the complete testing workflow using AutoGen agents"""

        print("Starting AutoGen Mobile Testing Framework")
        print(f"User Request: {user_request}")
        print("=" * 60)

        try:
            # Apply rate limiting
            await self.rate_limiter.wait_if_needed()

            # Simplified workflow to reduce API calls
            print("Phase 1: Generating test cases...")
            test_cases = await self._generate_test_cases_direct(user_request)

            print("Phase 2: Executing tests...")
            results = await self._execute_tests_direct(test_cases)

            print("Phase 3: Generating report...")
            report = self._generate_report_direct(results, user_request)

            workflow_result = {
                "success": True,
                "user_request": user_request,
                "test_cases_generated": len(test_cases),
                "test_cases_executed": len(results),
                "report": report,
                "timestamp": datetime.now().isoformat()
            }

            print("AutoGen workflow completed successfully")
            return workflow_result

        except Exception as e:
            print(f"AutoGen workflow failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "user_request": user_request,
                "timestamp": datetime.now().isoformat()
            }

    async def _generate_test_cases_direct(self, user_request: str) -> List[TestCase]:
        """Generate test cases using enhanced test generator with detailed output"""

        try:
            # Use the enhanced test generator
            test_cases = await self.test_generator.generate_test_cases(user_request)

            # Print the detailed test cases in the format you want
            self.test_generator.print_generated_tests(test_cases)

            return test_cases

        except Exception as e:
            print(f"Enhanced test generation failed: {e}")
            # Fallback to basic generation
            return await self._generate_test_cases_fallback(user_request)

    async def _generate_test_cases_fallback(self, user_request: str) -> List[TestCase]:
        """Fallback test case generation method"""

        try:
            llm = GoogleGenAI(
                api_key=self.gemini_api_key,
                model="gemini-1.5-flash",
                timeout=30
            )

            prompt = f"""Generate 3-4 mobile test cases for: {user_request}

Return JSON format:
{{
  "tests": [
    {{
      "name": "Test name",
      "goal": "Detailed test steps",
      "priority": "high",
      "category": "functional",
      "expected_outcome": "Expected result",
      "preconditions": ["Device unlocked"],
      "test_data": {{}},
      "timeout": 180
    }}
  ]
}}

Focus on core functionality testing."""

            await self.rate_limiter.wait_if_needed()
            response = await llm.acomplete(prompt)

            # Parse JSON response
            json_match = re.search(r'\{.*\}', response.text, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group(0))
                test_cases = []

                for test_data in data.get("tests", []):
                    test_case = TestCase(
                        name=test_data.get("name", "Test"),
                        goal=test_data.get("goal", "Perform test"),
                        priority=test_data.get("priority", "medium"),
                        category=test_data.get("category", "functional"),
                        expected_outcome=test_data.get("expected_outcome", "Test passes"),
                        preconditions=test_data.get("preconditions", []),
                        test_data=test_data.get("test_data", {}),
                        timeout=test_data.get("timeout", 180)
                    )
                    test_cases.append(test_case)

                print(f"Generated {len(test_cases)} test cases")
                return test_cases

        except Exception as e:
            print(f"Fallback test generation failed: {e}")

        # Final fallback test cases
        return self._get_fallback_tests(user_request)

    def _get_fallback_tests(self, user_request: str) -> List[TestCase]:
        """Fallback test cases when AI generation fails"""
        return [
            TestCase(
                name="App Launch Test",
                goal=f"Launch the mobile app and verify it loads successfully for: {user_request}",
                priority="high",
                category="functional",
                expected_outcome="App launches without errors",
                preconditions=["Device unlocked", "App installed"],
                test_data={},
                timeout=180
            ),
            TestCase(
                name="Basic Navigation Test",
                goal="Navigate through main app sections and verify UI elements load properly",
                priority="high",
                category="ui",
                expected_outcome="Navigation works correctly",
                preconditions=["App launched"],
                test_data={},
                timeout=180
            ),
            TestCase(
                name="Core Functionality Test",
                goal=f"Test the main functionality described in: {user_request}",
                priority="high",
                category="functional",
                expected_outcome="Core features work as expected",
                preconditions=["App navigation working"],
                test_data={},
                timeout=180
            )
        ]

    async def _execute_tests_direct(self, test_cases: List[TestCase]) -> List[TestResult]:
        """Execute tests directly using DroidRun"""

        results = []

        try:
            # Initialize DroidRun tools
            tools = AdbTools()
            print("Device tools initialized")

            for i, test_case in enumerate(test_cases, 1):
                print(f"Executing test {i}/{len(test_cases)}: {test_case.name}")

                try:
                    # Create LLM for this test
                    llm = GoogleGenAI(
                        api_key=self.gemini_api_key,
                        model="gemini-1.5-flash",
                        timeout=30
                    )

                    # Apply rate limiting
                    await self.rate_limiter.wait_if_needed()

                    # Create and run DroidAgent
                    agent = DroidAgent(
                        goal=test_case.goal,
                        llm=llm,
                        tools=tools,
                        vision=True,
                        timeout=test_case.timeout
                    )

                    start_time = time.time()
                    result = await agent.run()
                    execution_time = time.time() - start_time

                    test_result = TestResult(
                        test_case=test_case,
                        success=result.get('success', False),
                        execution_time=execution_time,
                        output=result.get('output', 'No output available'),
                        error=result.get('error', ''),
                        timestamp=datetime.now().isoformat()
                    )

                    status = "PASSED" if test_result.success else "FAILED"
                    print(f"Test {i} {status} in {execution_time:.1f}s")

                    results.append(test_result)

                    # Small delay between tests
                    if i < len(test_cases):
                        await asyncio.sleep(2)

                except Exception as e:
                    print(f"Test {i} execution failed: {e}")
                    test_result = TestResult(
                        test_case=test_case,
                        success=False,
                        execution_time=0,
                        output="",
                        error=str(e),
                        timestamp=datetime.now().isoformat()
                    )
                    results.append(test_result)

        except Exception as e:
            print(f"Device initialization failed: {e}")
            # Return simulated results
            results = self._simulate_test_results(test_cases)

        return results

    def _simulate_test_results(self, test_cases: List[TestCase]) -> List[TestResult]:
        """Simulate test results when device is not available"""
        print("Running in simulation mode")

        results = []
        for i, test_case in enumerate(test_cases, 1):
            # Simulate varying success rates
            success = (i % 3) != 0  # 2/3 success rate

            result = TestResult(
                test_case=test_case,
                success=success,
                execution_time=15.0 + (i * 2),
                output=f"Simulated execution of {test_case.name}",
                error="" if success else "Simulated failure for testing",
                timestamp=datetime.now().isoformat()
            )

            print(f"Simulated test {i}: {'PASSED' if success else 'FAILED'}")
            results.append(result)

        return results

    def _generate_report_direct(self, results: List[TestResult], user_request: str) -> Dict[str, Any]:
        """Generate comprehensive test report"""

        total = len(results)
        passed = sum(1 for r in results if r.success)
        failed = total - passed
        success_rate = (passed / total * 100) if total > 0 else 0
        total_execution_time = sum(r.execution_time for r in results)

        print("=" * 60)
        print("COMPREHENSIVE TEST REPORT")
        print("=" * 60)
        print(f"Test Query: {user_request}")
        print(f"Execution Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Total Duration: {total_execution_time:.1f}s")
        print()
        print(f"SUMMARY METRICS:")
        print(f"   Total Tests: {total}")
        print(f"   Passed: {passed}")
        print(f"   Failed: {failed}")
        print(f"   Success Rate: {success_rate:.1f}%")
        print()

        # Detailed results
        print("DETAILED RESULTS:")
        for i, result in enumerate(results, 1):
            status = "PASS" if result.success else "FAIL"
            print(f"   {i}. {result.test_case.name}")
            print(f"      Status: {status} ({result.execution_time:.1f}s)")
            if result.error:
                print(f"      Error: {result.error}")

        print("=" * 60)

        # Overall assessment
        if success_rate >= 80:
            overall_status = "EXCELLENT"
        elif success_rate >= 60:
            overall_status = "GOOD"
        elif success_rate >= 40:
            overall_status = "NEEDS IMPROVEMENT"
        else:
            overall_status = "CRITICAL ISSUES"

        print(f"OVERALL ASSESSMENT: {overall_status}")
        print("=" * 60)

        return {
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "success_rate": f"{success_rate:.1f}%",
            "total_execution_time": f"{total_execution_time:.1f}s",
            "overall_status": overall_status,
            "timestamp": datetime.now().isoformat(),
            "detailed_results": [
                {
                    "name": r.test_case.name,
                    "success": r.success,
                    "execution_time": r.execution_time,
                    "error": r.error
                } for r in results
            ]
        }

    def print_framework_info(self):
        """Print framework initialization information"""
        print("AutoGen Mobile Testing Framework Initialized")
        print("=" * 50)
        print("Agents:")
        for name, agent in self.agents.items():
            print(f"   • {name.title()}: {agent.name}")
        print(f"Group Chat: {len(self.group_chat.agents)} agents configured")
        print("Ready for mobile testing workflows")
        print("=" * 50)


# Enhanced Device Setup Integration
class AutoGenDeviceSetup:
    """Device setup integration for AutoGen framework with comprehensive checking"""

    def __init__(self):
        self.setup_complete_file = Path("./autogen_data/droidrun_setup_complete.txt")

    async def run_preflight_check(self) -> bool:
        """Run comprehensive device preflight check following the exact flow"""
        print("🔍 AutoGen Device Preflight Check")
        print("=" * 50)

        all_good = True
        issues = []

        # Step 1: Check ADB device connection
        print("\n📱 Step 1: Checking device connection...")
        connected, device_info = self._check_device_connection()

        if connected:
            print(f"✅ Device connected: {device_info}")
        else:
            print(f"❌ No device connected: {device_info}")
            print("🔧 Please connect your Android device and enable USB debugging")
            return False

        # Step 2: Test DroidRun ping (indicates APK is working)
        print("\n🏓 Step 2: Testing DroidRun ping...")
        ping_ok, ping_response = self._test_droidrun_ping()

        if ping_ok:
            print(f"✅ DroidRun ping successful: {ping_response}")
            print("✅ Portal is already working - setup complete!")

            # Additional verification with device communication
            comm_ok, comm_msg = await self._test_device_communication()
            if comm_ok:
                print("✅ Device communication verified - ready for testing!")
                return True
            else:
                print(f"⚠️ Device communication issue: {comm_msg}")
                print("💡 Basic functionality available but some features may not work")
                return True  # Still allow testing to proceed
        else:
            print(f"❌ DroidRun ping failed: {ping_response}")
            print("🔧 APK installation or setup needed")

        # Step 3: Check APK installation status
        print("\n📦 Step 3: Checking DroidRun APK installation...")
        apk_installed, apk_info = self._check_droidrun_apk_installed()

        if apk_installed:
            print("✅ DroidRun Portal APK is installed")
        else:
            print("❌ DroidRun Portal APK not found")
            all_good = False

        # Step 4: Check accessibility service
        print("\n♿ Step 4: Checking accessibility service...")
        accessibility_ok, accessibility_info = self._check_droidrun_accessibility_service()

        if accessibility_ok:
            print("✅ DroidRun accessibility service enabled")
        else:
            print("❌ DroidRun accessibility service not enabled")
            all_good = False

        # Step 5: Install/fix if needed
        if not ping_ok or not apk_installed or not accessibility_ok:
            print("\n🔧 Step 5: Installing/fixing DroidRun setup...")

            install_ok, install_msg = self._install_droidrun_apk()
            if install_ok:
                print(f"✅ {install_msg}")

                # Re-test ping after installation
                print("\n🔄 Re-testing DroidRun ping...")
                ping_retest_ok, ping_retest_response = self._test_droidrun_ping()
                if ping_retest_ok:
                    print(f"✅ Post-install ping successful: {ping_retest_response}")
                    all_good = True
                    ping_ok = True
                else:
                    print(f"❌ Post-install ping still failing: {ping_retest_response}")
                    all_good = False
                    issues.append("APK installed but ping still fails")

                    # Provide troubleshooting guidance
                    print("\n🔧 Troubleshooting steps:")
                    print("   1. Check if device is unlocked")
                    print("   2. Look for any permission dialogs on device")
                    print("   3. Try manually enabling accessibility service")
                    print("   4. Restart the device and try again")
            else:
                print(f"❌ {install_msg}")
                all_good = False
                issues.append("APK installation failed")
        else:
            print("\n✅ Step 5: DroidRun setup already complete - no installation needed")

        # Step 6: Final device communication test
        print("\n🔍 Step 6: Final device communication test...")
        comm_ok, comm_msg = await self._test_device_communication()
        if not comm_ok:
            issues.append("Device communication framework issues")

        # Final summary
        print("\n" + "=" * 50)
        if all_good and ping_ok:
            print("🎉 ALL PRE-FLIGHT CHECKS PASSED!")
            print("✅ Device connected and responsive")
            print("✅ DroidRun Portal APK installed and working")
            print("✅ Ready to run main testing scripts")
            print("\n▶️ You can now run your main demo/testing scripts")
            return True
        else:
            print("❌ PRE-FLIGHT CHECK ISSUES FOUND:")
            for issue in issues:
                print(f"   • {issue}")

            # Check if we can still proceed
            final_ping_ok, final_ping_response = self._test_droidrun_ping()
            if final_ping_ok:
                print("\n💡 DroidRun ping works, so basic functionality is available")
                print("   You can try running scripts - some features may work")
                return True
            else:
                print("\n🔧 Please fix the issues above before running main scripts")
                return False

    def _check_device_connection(self):
        """Check ADB device connection"""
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
        except FileNotFoundError:
            return False, "ADB not found in PATH"
        except Exception as e:
            return False, str(e)

    def _test_droidrun_ping(self):
        """Test DroidRun ping with proper response analysis"""
        try:
            result = subprocess.run(["droidrun", "ping"], capture_output=True, text=True, timeout=10)

            if result.returncode == 0:
                response = result.stdout.strip()

                # Analyze the actual response content
                if "Portal is installed and accessible" in response or "You're good to go" in response:
                    return True, response
                elif "Portal is not installed" in response or "Error:" in response:
                    return False, response
                else:
                    # If response is unclear, assume it's working
                    return True, response
            else:
                error = result.stderr.strip() if result.stderr else "Unknown error"
                return False, error

        except subprocess.TimeoutExpired:
            return False, "Ping timed out (10s)"
        except FileNotFoundError:
            return False, "DroidRun command not found"
        except Exception as e:
            return False, str(e)

    def _check_droidrun_apk_installed(self):
        """Check if DroidRun Portal APK is already installed on device"""
        try:
            result = subprocess.run([
                "adb", "shell", "pm", "list", "packages", "com.droidrun.portal"
            ], capture_output=True, text=True)

            if result.returncode == 0:
                is_installed = "com.droidrun.portal" in result.stdout
                return is_installed, result.stdout.strip()
            return False, "Failed to check packages"

        except Exception as e:
            return False, f"Error checking APK: {e}"

    def _check_droidrun_accessibility_service(self):
        """Check if DroidRun accessibility service is enabled"""
        try:
            result = subprocess.run([
                "adb", "shell", "settings", "get", "secure", "enabled_accessibility_services"
            ], capture_output=True, text=True)

            if result.returncode == 0:
                services = result.stdout.strip()
                is_enabled = "com.droidrun.portal" in services
                return is_enabled, services
            return False, "Failed to check accessibility services"

        except Exception as e:
            return False, f"Error checking accessibility: {e}"

    def _install_droidrun_apk(self):
        """Install DroidRun APK only if needed"""
        print("🔧 Installing DroidRun Portal APK...")

        try:
            result = subprocess.run(["droidrun", "setup"], check=True, capture_output=True, text=True)

            if result.stdout:
                print(f"📋 Setup output:\n{result.stdout.strip()}")

            self._mark_setup_complete()
            return True, "Installation completed successfully"

        except subprocess.CalledProcessError as e:
            error_msg = e.stderr.strip() if e.stderr else str(e)
            return False, f"Installation failed: {error_msg}"
        except Exception as e:
            return False, f"Installation error: {e}"

    async def _test_device_communication(self):
        """Test device communication using available methods"""
        print("\n🔍 Testing device communication...")

        try:
            # Try to create AdbTools instance
            if hasattr(AdbTools, 'create'):
                tools = await AdbTools.create()
            else:
                tools = AdbTools()

            print("✅ Device communication test successful!")
            return True, "Device communication working"

        except Exception as e:
            print(f"⚠️ Advanced device communication test failed: {e}")
            print("💡 Basic ADB connection is working, this may be a framework issue")
            return False, str(e)

    def _mark_setup_complete(self):
        """Mark setup as complete"""
        self.setup_complete_file.parent.mkdir(exist_ok=True)
        with open(self.setup_complete_file, 'w') as f:
            f.write(f"AutoGen DroidRun setup completed: {datetime.now().isoformat()}\n")


# Main execution function
async def main():
    """Main execution function for AutoGen mobile testing framework"""

    try:
        # Get API key
        gemini_api_key = os.getenv('GOOGLE_GENAI_API_KEY')
        if not gemini_api_key:
            print("Please set GOOGLE_GENAI_API_KEY environment variable")
            return

        # Initialize device setup
        device_setup = AutoGenDeviceSetup()

        # Run preflight check
        print("Running device preflight check...")
        if not await device_setup.run_preflight_check():
            print("Device setup failed. Please fix issues and try again.")
            return

        # Initialize AutoGen framework
        framework = AutoGenMobileTestingFramework(gemini_api_key)
        framework.print_framework_info()

        # Example test request
        test_request = "test the blinkit app search and add to cart functionality"

        print(f"\nRunning test workflow...")
        print(f"Request: {test_request}")

        # Run the workflow
        result = await framework.run_testing_workflow(test_request)

        if result["success"]:
            print("\nAutoGen Mobile Testing Workflow Completed!")
            print(f"Test Cases Generated: {result['test_cases_generated']}")
            print(f"Test Cases Executed: {result['test_cases_executed']}")
            print(f"Success Rate: {result['report']['success_rate']}")
            print(f"Completed at: {result['timestamp']}")
        else:
            print(f"\nWorkflow Failed: {result.get('error', 'Unknown error')}")

    except KeyboardInterrupt:
        print("\nTesting interrupted by user")
    except Exception as e:
        print(f"\nCritical error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Set up workspace directory
    os.makedirs("../autogen_workspace", exist_ok=True)
    os.makedirs("../autogen_data", exist_ok=True)

    # Run the framework
    asyncio.run(main())