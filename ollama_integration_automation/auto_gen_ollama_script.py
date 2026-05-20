#!/usr/bin/env python3
"""
Single Model Ollama AutoGen Mobile Testing Framework
==================================================
Simplified implementation using only one Ollama model:
- Uses mistral:latest for all AI operations
- Streamlined agent setup and communication
- Enhanced error handling and recovery
- Mobile test execution with evidence collection
"""

import asyncio
import subprocess
import json
import requests
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from autogen import AssistantAgent, UserProxyAgent, GroupChat, GroupChatManager
import time

# Configuration
OLLAMA_BASE_URL = "http://localhost:11434"
EVIDENCE_DIR = Path("./evidence")
REPORTS_DIR = Path("./reports")

# Single model configuration
SELECTED_MODEL = "mistral:latest"


class SimpleOllamaClient:
    """Simple Ollama client for single model operation"""

    def __init__(self, model_name: str = SELECTED_MODEL, base_url: str = OLLAMA_BASE_URL):
        self.base_url = base_url
        self.model_name = model_name
        self.is_healthy = False
        self.response_time = 0.0

        # Test model health on initialization
        self._test_model_health()

    def _test_model_health(self):
        """Test if the model is healthy and responsive"""
        try:
            print(f"Testing {self.model_name}...")
            start_time = time.time()

            payload = {
                "model": self.model_name,
                "prompt": "Respond with 'READY' if you are working correctly.",
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "max_tokens": 10
                }
            }

            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=30
            )

            self.response_time = time.time() - start_time

            if response.status_code == 200:
                result = response.json().get('response', '').upper()
                self.is_healthy = 'READY' in result
                status = "Healthy" if self.is_healthy else f"Unexpected response: {result}"
                print(f"Model test: {status} ({self.response_time:.1f}s)")
            else:
                print(f"Model test failed: HTTP {response.status_code}")
                self.is_healthy = False

        except Exception as e:
            print(f"Model test error: {e}")
            self.is_healthy = False

    def generate_response(self, prompt: str, system_prompt: str = "") -> str:
        """Generate response using the single model"""
        if not self.is_healthy:
            return f"Error: {self.model_name} is not available"

        try:
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "system": system_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "top_p": 0.9,
                    "max_tokens": 2000
                }
            }

            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=120
            )

            if response.status_code == 200:
                return response.json()['response']
            else:
                return f"Error: {response.status_code} - {response.text}"

        except Exception as e:
            return f"Generation failed: {str(e)}"


class MobileTestExecutor:
    """Mobile test executor with evidence collection"""

    def __init__(self, ollama_client: SimpleOllamaClient):
        self.ollama_client = ollama_client
        self.execution_history = []

    async def execute_test(self, goal: str, test_id: str) -> Dict:
        """Execute mobile test with evidence collection"""
        try:
            print(f"Executing test: {test_id}")
            print(f"Goal: {goal[:100]}...")

            # Capture pre-test state
            pre_state = await self.capture_device_state(f"{test_id}_before")

            # Execute test (simulated since DroidRun might not be available)
            start_time = datetime.now()
            result = await self.simulate_test_execution(goal)
            end_time = datetime.now()

            # Capture post-test state
            post_state = await self.capture_device_state(f"{test_id}_after")

            # AI analysis of execution
            analysis = await self.analyze_execution_result(result, pre_state, post_state)

            execution_result = {
                "success": result.get('success', False),
                "output": result.get('output', 'No output'),
                "error": result.get('error', None),
                "execution_time": (end_time - start_time).total_seconds(),
                "evidence": {
                    "pre_state": pre_state,
                    "post_state": post_state
                },
                "ai_analysis": analysis
            }

            self.execution_history.append(execution_result)
            return execution_result

        except Exception as e:
            error_result = {
                "success": False,
                "output": "",
                "error": str(e),
                "execution_time": 0,
                "evidence": {},
                "ai_analysis": f"Execution failed: {str(e)}"
            }
            self.execution_history.append(error_result)
            return error_result

    async def simulate_test_execution(self, goal: str) -> Dict:
        """Simulate test execution - replace with real implementation"""
        try:
            # Simulate processing time
            await asyncio.sleep(2)

            # Simple simulation logic
            goal_lower = goal.lower()
            if any(keyword in goal_lower for keyword in ["login", "search", "open", "tap", "click"]):
                return {
                    "success": True,
                    "output": f"Successfully simulated: {goal[:50]}...",
                    "error": None
                }
            else:
                return {
                    "success": False,
                    "output": "",
                    "error": f"Simulation not implemented for: {goal[:50]}..."
                }

        except Exception as e:
            return {
                "success": False,
                "output": "",
                "error": str(e)
            }

    async def capture_device_state(self, filename: str) -> Dict:
        """Capture device state with screenshot and basic info"""
        try:
            EVIDENCE_DIR.mkdir(exist_ok=True)
            state = {}

            # Screenshot
            screenshot_path = await self.capture_screenshot(filename)
            if screenshot_path:
                state["screenshot"] = screenshot_path

            # Current activity
            try:
                result = subprocess.run([
                    "adb", "shell", "dumpsys", "activity", "activities", "|", "head", "-20"
                ], capture_output=True, text=True, timeout=10, shell=True)

                if result.returncode == 0:
                    state["activity_info"] = result.stdout[:500]  # Limit size
            except Exception:
                state["activity_info"] = "Unable to capture activity info"

            # Package count
            try:
                result = subprocess.run([
                    "adb", "shell", "pm", "list", "packages", "-3"
                ], capture_output=True, text=True, timeout=15)

                if result.returncode == 0:
                    state["installed_apps_count"] = len(result.stdout.strip().split('\n'))
            except Exception:
                state["installed_apps_count"] = 0

            state["timestamp"] = datetime.now().isoformat()
            return state

        except Exception as e:
            return {"error": str(e), "timestamp": datetime.now().isoformat()}

    async def capture_screenshot(self, filename: str) -> Optional[str]:
        """Capture screenshot with retry logic"""
        for attempt in range(3):
            try:
                filepath = EVIDENCE_DIR / f"{filename}.png"

                result = subprocess.run([
                    "adb", "exec-out", "screencap", "-p"
                ], capture_output=True, timeout=30)

                if result.returncode == 0 and result.stdout:
                    with open(filepath, 'wb') as f:
                        f.write(result.stdout)
                    return str(filepath)

                # Wait before retry
                if attempt < 2:
                    await asyncio.sleep(2)

            except Exception as e:
                if attempt < 2:
                    print(f"Screenshot attempt {attempt + 1} failed, retrying...")
                    await asyncio.sleep(2)
                else:
                    print(f"Screenshot failed: {e}")

        return None

    async def analyze_execution_result(self, result: Dict, pre_state: Dict, post_state: Dict) -> str:
        """AI analysis of execution results"""
        try:
            analysis_prompt = f"""
Analyze this mobile test execution:

RESULT: {json.dumps(result, indent=2)}

PRE-TEST STATE: {json.dumps(pre_state, indent=2)}

POST-TEST STATE: {json.dumps(post_state, indent=2)}

Provide a brief analysis covering:
1. What likely happened during execution
2. Success indicators or failure reasons
3. Any notable changes between states
4. Recommendations for improvement

Keep response under 150 words and be specific.
"""

            analysis = self.ollama_client.generate_response(
                analysis_prompt,
                "You are a mobile testing expert analyzing test execution results."
            )

            return analysis[:400]  # Limit length

        except Exception as e:
            return f"Analysis failed: {str(e)}"


class SingleModelAutoGenFramework:
    """AutoGen framework using single model for all agents"""

    def __init__(self, ollama_client: SimpleOllamaClient):
        self.ollama_client = ollama_client
        self.executor = MobileTestExecutor(ollama_client)
        self.test_results = []
        self.conversation_history = []

        # Initialize agents
        self.setup_agents()

    def create_ollama_config(self, temperature: float = 0.1) -> Dict:
        """Create config for single Ollama model"""
        return {
            "config_list": [{
                "model": self.ollama_client.model_name,
                "base_url": OLLAMA_BASE_URL,
                "api_type": "ollama",
                "api_key": "ollama"
            }],
            "temperature": temperature,
            "timeout": 120
        }

    def setup_agents(self):
        """Setup AutoGen agents using single model"""

        # Test Strategist - plans testing approach
        self.test_strategist = AssistantAgent(
            name="TestStrategist",
            system_message="""You are a Mobile Test Strategist. You analyze user requests and create testing strategies.

Your role:
- Break down testing requests into specific test scenarios
- Identify key areas that need testing
- Prioritize tests based on risk and importance
- Consider both positive and negative test cases

Format your response as:
"STRATEGY ANALYSIS:
Primary Focus: [main areas to test]
Key Scenarios: [list 3-4 specific test scenarios]
Risk Areas: [potential problem areas]
Priority Order: [suggested testing sequence]

TestDesigner: Please create detailed test cases for these scenarios."

Be specific and actionable.""",
            llm_config=self.create_ollama_config(0.2)
        )

        # Test Designer - creates detailed test cases
        self.test_designer = AssistantAgent(
            name="TestDesigner",
            system_message="""You are a Mobile Test Case Designer. You create detailed, executable test procedures.

Your role:
- Convert strategies into specific test cases
- Define clear steps and expected outcomes
- Consider user experience and edge cases
- Ensure tests are comprehensive but practical

Format your response as:
"TEST CASES:

1. TEST: [descriptive name]
   OBJECTIVE: [what we're testing]
   STEPS: [numbered step-by-step actions]
   EXPECTED: [clear success criteria]

2. TEST: [next test case]
   [same format]

EvidenceCollector: We need screenshots at [specific points]."

Create clear, executable test procedures.""",
            llm_config=self.create_ollama_config(0.15)
        )

        # Evidence Collector - manages test evidence
        self.evidence_collector = AssistantAgent(
            name="EvidenceCollector",
            system_message="""You are a Test Evidence Specialist. You define what evidence to collect and analyze results.

Your role:
- Specify what evidence is needed for each test
- Analyze screenshots and execution data
- Identify success/failure indicators
- Recommend additional evidence collection

Format your response as:
"EVIDENCE PLAN:
Screenshot Points: [when to capture screens]
Data Points: [what information to collect]
Success Indicators: [what shows test passed]
Failure Indicators: [what shows test failed]

POST-EXECUTION:
Key Findings: [analysis of collected evidence]
Test Outcomes: [pass/fail determination]

Analyst: Here are the key findings for your report."

Focus on concrete, observable evidence.""",
            llm_config=self.create_ollama_config(0.1)
        )

        # Test Analyst - provides final analysis and reporting
        self.test_analyst = AssistantAgent(
            name="TestAnalyst",
            system_message="""You are a Test Results Analyst. You synthesize results and provide insights.

Your role:
- Analyze overall test execution results
- Identify patterns and trends
- Provide actionable recommendations
- Create summary reports

Format your response as:
"TEST ANALYSIS:
Overall Result: [summary of all test outcomes]
Key Findings: [most important discoveries]
Issues Found: [problems identified]
Recommendations: [suggested next steps]
Confidence Level: [how reliable are results]

NEXT STEPS:
Immediate: [urgent actions needed]
Follow-up: [additional testing recommended]"

Provide clear, actionable insights.""",
            llm_config=self.create_ollama_config(0.2)
        )

        # Human Proxy - coordinates execution
        self.human_proxy = UserProxyAgent(
            name="TestCoordinator",
            system_message="You coordinate the testing process and execute tests when ready.",
            human_input_mode="NEVER",
            max_consecutive_auto_reply=3,
            code_execution_config=False
        )

    async def run_testing_session(self, user_request: str):
        """Run complete testing session"""

        print(f"\nStarting Single Model AutoGen Testing")
        print("=" * 60)
        print(f"Request: {user_request}")
        print(f"AI Model: {self.ollama_client.model_name}")

        # Phase 1: Strategic Planning
        await self.run_planning_phase(user_request)

        # Phase 2: Test Execution
        await self.run_execution_phase()

        # Phase 3: Analysis and Reporting
        await self.run_analysis_phase()

        # Generate final report
        await self.generate_final_report(user_request)

    async def run_planning_phase(self, user_request: str):
        """Phase 1: Strategic planning and test case design"""
        print(f"\nPHASE 1: STRATEGIC PLANNING")
        print("-" * 40)

        # Setup group chat for planning
        planning_agents = [
            self.human_proxy,
            self.test_strategist,
            self.test_designer,
            self.evidence_collector
        ]

        group_chat = GroupChat(
            agents=planning_agents,
            messages=[],
            max_round=15,
            speaker_selection_method="round_robin"
        )

        chat_manager = GroupChatManager(
            groupchat=group_chat,
            llm_config=self.create_ollama_config()
        )

        # Start planning discussion
        planning_message = f"""
MOBILE TESTING REQUEST: {user_request}

TestStrategist: Please analyze this request and provide a testing strategy.

TestDesigner: Based on the strategy, create specific test cases.

EvidenceCollector: Define what evidence we need to collect for validation.

Let's collaborate to create a comprehensive testing plan.
"""

        try:
            result = self.human_proxy.initiate_chat(
                chat_manager,
                message=planning_message
            )

            self.conversation_history.append({
                "phase": "planning",
                "messages": group_chat.messages.copy(),
                "timestamp": datetime.now().isoformat()
            })

            print(f"Planning complete - {len(group_chat.messages)} messages exchanged")

        except Exception as e:
            print(f"Planning phase error: {e}")

    async def run_execution_phase(self):
        """Phase 2: Execute the planned tests"""
        print(f"\nPHASE 2: TEST EXECUTION")
        print("-" * 40)

        # Extract test cases from planning conversation
        test_cases = self.extract_test_cases_from_conversation()

        if not test_cases:
            print("No specific test cases found, using fallback tests")
            test_cases = self.create_fallback_tests()

        print(f"Executing {len(test_cases)} test cases...")

        for i, test_case in enumerate(test_cases, 1):
            print(f"\nTest {i}/{len(test_cases)}: {test_case['name']}")

            result = await self.executor.execute_test(
                test_case['goal'],
                f"test_{i:03d}"
            )

            self.test_results.append({
                "test_name": test_case['name'],
                "test_goal": test_case['goal'],
                **result
            })

            status = "PASSED" if result['success'] else "FAILED"
            print(f"Result: {status}")

            # Brief pause between tests
            await asyncio.sleep(1)

        print(f"\nExecution complete: {len(self.test_results)} tests executed")

    async def run_analysis_phase(self):
        """Phase 3: Analyze results with AI agents"""
        print(f"\nPHASE 3: RESULTS ANALYSIS")
        print("-" * 40)

        # Prepare results summary
        results_summary = self.create_results_summary()

        # Setup analysis group chat
        analysis_agents = [
            self.human_proxy,
            self.evidence_collector,
            self.test_analyst
        ]

        group_chat = GroupChat(
            agents=analysis_agents,
            messages=[],
            max_round=10,
            speaker_selection_method="round_robin"
        )

        chat_manager = GroupChatManager(
            groupchat=group_chat,
            llm_config=self.create_ollama_config()
        )

        # Start analysis discussion
        analysis_message = f"""
TEST EXECUTION RESULTS:

{results_summary}

EvidenceCollector: Please analyze all collected evidence and test outcomes.

TestAnalyst: Provide comprehensive analysis and recommendations.

Let's determine the overall testing results and next steps.
"""

        try:
            result = self.human_proxy.initiate_chat(
                chat_manager,
                message=analysis_message
            )

            self.conversation_history.append({
                "phase": "analysis",
                "messages": group_chat.messages.copy(),
                "timestamp": datetime.now().isoformat()
            })

            print(f"Analysis complete - insights generated")

        except Exception as e:
            print(f"Analysis phase error: {e}")

    def extract_test_cases_from_conversation(self) -> List[Dict]:
        """Extract test cases from agent conversations"""
        test_cases = []

        for conversation in self.conversation_history:
            for message in conversation['messages']:
                content = message.get('content', '')

                if 'TEST:' in content or 'TEST CASE' in content:
                    lines = content.split('\n')
                    current_test = {}

                    for line in lines:
                        line = line.strip()
                        if line.startswith('TEST:') or 'TEST:' in line:
                            test_name = line.split('TEST:')[-1].strip()
                            current_test['name'] = test_name
                        elif line.startswith('OBJECTIVE:'):
                            current_test['goal'] = line.replace('OBJECTIVE:', '').strip()
                        elif line.startswith('STEPS:') and current_test.get('goal'):
                            # Found complete test case
                            test_cases.append({
                                'name': current_test.get('name', 'Agent Test'),
                                'goal': current_test['goal']
                            })
                            current_test = {}

        # Remove duplicates and limit
        unique_tests = []
        seen_goals = set()

        for test in test_cases:
            goal_key = test['goal'][:30]
            if goal_key not in seen_goals:
                unique_tests.append(test)
                seen_goals.add(goal_key)

        return unique_tests[:3]  # Limit to 3 tests

    def create_fallback_tests(self) -> List[Dict]:
        """Create fallback tests when no specific tests found"""
        return [
            {
                'name': 'App Launch Test',
                'goal': 'Launch the target app and verify it opens successfully'
            },
            {
                'name': 'Basic Navigation Test',
                'goal': 'Navigate through main screens and verify basic functionality'
            }
        ]

    def create_results_summary(self) -> str:
        """Create summary of test results for analysis"""
        if not self.test_results:
            return "No test results available."

        total_tests = len(self.test_results)
        passed_tests = sum(1 for r in self.test_results if r['success'])

        summary = f"""
TEST EXECUTION SUMMARY:
Total Tests: {total_tests}
Passed: {passed_tests}
Failed: {total_tests - passed_tests}
Success Rate: {(passed_tests / total_tests) * 100:.1f}%

INDIVIDUAL RESULTS:
"""

        for i, result in enumerate(self.test_results, 1):
            status = "PASS" if result['success'] else "FAIL"
            summary += f"""
{i}. {status}: {result['test_name']}
   Goal: {result['test_goal'][:80]}...
   Analysis: {result.get('ai_analysis', 'No analysis')[:100]}...
"""
            if result.get('error'):
                summary += f"   Error: {result['error'][:80]}...\n"

        return summary

    async def generate_final_report(self, user_request: str):
        """Generate comprehensive final report"""
        print(f"\nFINAL TEST REPORT")
        print("=" * 60)

        # Basic metrics
        total_tests = len(self.test_results)
        passed_tests = sum(1 for r in self.test_results if r['success'])

        print(f"Original Request: {user_request}")
        print(f"AI Model Used: {self.ollama_client.model_name}")
        print(f"Execution Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        print(f"\nTest Metrics:")
        print(f"  Total Tests: {total_tests}")
        print(f"  Passed: {passed_tests}")
        print(f"  Success Rate: {(passed_tests / total_tests) * 100:.1f}%" if total_tests > 0 else "N/A")

        print(f"\nAgent Collaboration:")
        for i, conv in enumerate(self.conversation_history, 1):
            phase = conv['phase'].title()
            msg_count = len(conv['messages'])
            print(f"  Phase {i} - {phase}: {msg_count} messages")

        print(f"\nDetailed Results:")
        for i, result in enumerate(self.test_results, 1):
            status = "PASS" if result['success'] else "FAIL"
            print(f"  {i}. {status}: {result['test_name']}")
            print(f"     Time: {result.get('execution_time', 0):.1f}s")
            if result.get('ai_analysis'):
                print(f"     AI: {result['ai_analysis'][:80]}...")

        # Save report
        await self.save_report(user_request)

        print("=" * 60)

    async def save_report(self, user_request: str):
        """Save detailed report to file"""
        try:
            REPORTS_DIR.mkdir(exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

            report_data = {
                "metadata": {
                    "user_request": user_request,
                    "execution_timestamp": datetime.now().isoformat(),
                    "model_used": self.ollama_client.model_name,
                    "framework": "Single Model AutoGen"
                },
                "metrics": {
                    "total_tests": len(self.test_results),
                    "passed_tests": sum(1 for r in self.test_results if r['success']),
                    "success_rate": (sum(1 for r in self.test_results if r['success']) / len(
                        self.test_results)) * 100 if self.test_results else 0
                },
                "test_results": self.test_results,
                "conversation_history": self.conversation_history
            }

            report_file = REPORTS_DIR / f"single_model_report_{timestamp}.json"
            with open(report_file, 'w') as f:
                json.dump(report_data, f, indent=2, default=str)

            print(f"Report saved: {report_file}")

        except Exception as e:
            print(f"Failed to save report: {e}")


class SimpleSetupChecker:
    """Simple setup checker for single model operation"""

    def __init__(self, model_name: str = SELECTED_MODEL):
        self.model_name = model_name

    def check_device_connection(self) -> bool:
        """Check if Android device is connected"""
        try:
            result = subprocess.run(["adb", "devices"], capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                devices = [line for line in lines[1:] if line.strip() and 'device' in line]
                return len(devices) > 0
        except Exception:
            return False

    def check_ollama_and_model(self) -> Tuple[bool, str]:
        """Check Ollama service and model availability"""
        try:
            # Check service
            response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
            if response.status_code != 200:
                return False, "Ollama service not running"

            # Check model availability
            models = response.json().get('models', [])
            model_names = [model['name'] for model in models]

            if self.model_name not in model_names:
                return False, f"Model {self.model_name} not found. Available: {model_names}"

            return True, f"Model {self.model_name} is available"

        except Exception as e:
            return False, f"Ollama check failed: {e}"

    async def verify_setup(self) -> bool:
        """Verify complete setup"""
        print("SETUP VERIFICATION")
        print("=" * 40)

        # Check device
        print("Device Connection:", end=" ")
        if self.check_device_connection():
            print("OK")
            device_ok = True
        else:
            print("FAILED - No Android device connected")
            device_ok = False

        # Check Ollama and model
        print("Ollama & Model:", end=" ")
        ollama_ok, ollama_msg = self.check_ollama_and_model()
        print("OK" if ollama_ok else f"FAILED - {ollama_msg}")

        # Create directories
        print("Directories:", end=" ")
        try:
            EVIDENCE_DIR.mkdir(exist_ok=True)
            REPORTS_DIR.mkdir(exist_ok=True)
            print("OK")
            dirs_ok = True
        except Exception as e:
            print(f"FAILED - {e}")
            dirs_ok = False

        # Overall result
        all_ok = device_ok and ollama_ok and dirs_ok
        print("=" * 40)
        print("READY" if all_ok else "SETUP ISSUES - Please resolve before continuing")
        print("=" * 40)

        return all_ok


async def main():
    """Main function for single model testing"""

    print("SINGLE MODEL OLLAMA AUTOGEN FRAMEWORK")
    print("=" * 50)
    print(f"Using AI Model: {SELECTED_MODEL}")

    # Setup verification
    setup_checker = SimpleSetupChecker(SELECTED_MODEL)
    if not await setup_checker.verify_setup():
        return

    # Initialize framework
    ollama_client = SimpleOllamaClient(SELECTED_MODEL)
    if not ollama_client.is_healthy:
        print(f"Error: {SELECTED_MODEL} is not working properly")
        return

    framework = SingleModelAutoGenFramework(ollama_client)

    # Test scenarios
    test_scenarios = [
        "Test Flipkart app - search for products and add to cart",
        "Test Instagram app - login and browse feed functionality",
        "Test WhatsApp - send messages and check media sharing",
        "Test Google Maps - search locations and get directions"
    ]

    print(f"\nAvailable test scenarios:")
    for i, scenario in enumerate(test_scenarios, 1):
        print(f"  {i}. {scenario}")

    # Auto-select first scenario
    selected_request = test_scenarios[0]
    print(f"\nSelected: {selected_request}")

    try:
        print(f"\nStarting testing session...")
        await framework.run_testing_session(selected_request)
        print(f"\nTesting session completed successfully!")

    except KeyboardInterrupt:
        print(f"\nTesting interrupted by user")
    except Exception as e:
        print(f"\nTesting failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    print("Starting Single Model Framework...")
    asyncio.run(main())