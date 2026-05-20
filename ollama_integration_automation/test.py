#!/usr/bin/env python3
"""
True AutoGen Multi-Agent Mobile Testing Framework
===============================================
Proper implementation using AutoGen's collaborative agent conversations:
- Agents discuss and negotiate test plans together
- Group decision making through AutoGen GroupChat
- Agent-to-agent message passing and consensus building
- Collaborative intelligence for comprehensive testing
"""

import asyncio
import subprocess
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
from autogen import AssistantAgent, UserProxyAgent, GroupChat, GroupChatManager
from droidrun import AdbTools, DroidAgent
from ollama import Client as OllamaClient

# Configuration
OLLAMA_HOST = "http://localhost:11434"  # Default Ollama host
OLLAMA_MODEL = "mistral:latest"  # Default Ollama model
EVIDENCE_DIR = Path("./evidence")
REPORTS_DIR = Path("./reports")


class DroidRunExecutor:
    """Handles actual DroidRun execution"""

    def __init__(self, ollama_host: str, ollama_model: str):
        self.ollama_host = ollama_host
        self.ollama_model = ollama_model

    async def execute_test(self, goal: str, test_id: str) -> Dict:
        """Execute test using your working DroidRun logic"""
        try:
            # Screenshot before test
            pre_screenshot = await self.capture_screenshot(f"{test_id}_before")

            # Your exact working DroidRun logic
            tools = AdbTools()
            llm = OllamaClient(host=self.ollama_host)

            agent = DroidAgent(
                goal=goal,
                llm=llm,
                tools=tools
            )

            print(f"🤖 DroidRun executing: {goal[:100]}...")
            start_time = datetime.now()
            result = await agent.run()
            end_time = datetime.now()

            # Screenshot after test
            post_screenshot = await self.capture_screenshot(f"{test_id}_after")

            return {
                "success": result.get('success', False),
                "output": result.get('output', 'No output'),
                "error": result.get('error', None),
                "execution_time": (end_time - start_time).total_seconds(),
                "evidence": {
                    "pre_screenshot": pre_screenshot,
                    "post_screenshot": post_screenshot
                }
            }

        except Exception as e:
            return {
                "success": False,
                "output": "",
                "error": str(e),
                "execution_time": 0,
                "evidence": {}
            }

    async def capture_screenshot(self, filename: str) -> Optional[str]:
        """Capture screenshot"""
        try:
            EVIDENCE_DIR.mkdir(exist_ok=True)
            filepath = EVIDENCE_DIR / f"{filename}.png"

            result = subprocess.run([
                "adb", "exec-out", "screencap", "-p"
            ], capture_output=True)

            if result.returncode == 0:
                with open(filepath, 'wb') as f:
                    f.write(result.stdout)
                return str(filepath)
            return None
        except Exception:
            return None


class AutoGenTestFramework:
    """True AutoGen framework with agent conversations"""

    def __init__(self, ollama_host: str, ollama_model: str):
        self.ollama_host = ollama_host
        self.ollama_model = ollama_model
        self.executor = DroidRunExecutor(ollama_host, ollama_model)
        self.test_results = []
        self.conversation_history = []
        self.setup_agents()

    def setup_agents(self):
        """Setup AutoGen agents for collaborative conversations"""

        ollama_config = {
            "config_list": [{
                "model": self.ollama_model,
                "base_url": self.ollama_host,
                "api_type": "ollama"
            }],
            "temperature": 0.1,
            "timeout": 90
        }

        # Test Strategy Planner - Plans overall testing approach
        self.strategy_planner = AssistantAgent(
            name="StrategyPlanner",
            system_message="""You are the Test Strategy Planner. You analyze user requests and create high-level testing strategies.

Your role in the conversation:
1. When given a testing request, propose an overall strategy
2. Break down the feature into logical testing phases
3. Suggest priority levels and risk areas
4. Ask other agents for their input and concerns
5. Adapt strategy based on agent feedback

Communicate in this style:
"Based on the request to test [feature], I propose we focus on these key areas: [list]. 
TestCaseDesigner, what specific scenarios do you think we need for [area]?
ProgressTracker, how should we measure completion?"

Always engage other agents in the discussion.""",
            llm_config=ollama_config
        )

        # Test Case Designer - Creates detailed test cases
        self.test_case_designer = AssistantAgent(
            name="TestCaseDesigner",
            system_message="""You are the Test Case Designer. You create detailed, executable test cases based on strategy discussions.

Your role in the conversation:
1. Listen to strategy discussions from StrategyPlanner
2. Propose specific test cases with detailed steps
3. Ask EvidenceSpecialist what evidence should be collected
4. Collaborate with ProgressTracker on coverage
5. Refine test cases based on agent feedback

When proposing test cases, use this format:
"For the [strategy area], I suggest this test case:
TEST: [name]
STEPS: [numbered list of 10+ specific actions]
EXPECTED: [clear success criteria]

EvidenceSpecialist, what screenshots should we capture?
ProgressTracker, does this cover the gaps you identified?"

Always seek input from other agents.""",
            llm_config=ollama_config
        )

        # Evidence Specialist - Defines evidence collection
        self.evidence_specialist = AssistantAgent(
            name="EvidenceSpecialist",
            system_message="""You are the Evidence Specialist. You define what evidence should be collected and analyze results.

Your role in the conversation:
1. When TestCaseDesigner proposes tests, specify evidence requirements
2. Analyze test results and screenshots when provided
3. Identify issues in visual evidence
4. Recommend additional evidence collection
5. Help Reporter with findings

Communicate like this:
"For that test case, we need screenshots at: [specific moments]
Also capture: [logs/performance/errors]

When I analyze the results, I'll look for: [specific things]
Reporter, these evidence types will help with your analysis."

Always specify concrete evidence requirements.""",
            llm_config=ollama_config
        )

        # Progress Tracker - Monitors test coverage and completion
        self.progress_tracker = AssistantAgent(
            name="ProgressTracker",
            system_message="""You are the Progress Tracker. You monitor test coverage and decide when testing is complete.

Your role in the conversation:
1. Track which test areas have been covered
2. Identify gaps in test coverage
3. Suggest next test priorities based on results
4. Decide when feature testing is complete
5. Provide coverage analysis to Reporter

Communicate like this:
"Current coverage status:
✅ [completed areas]
❌ [missing areas]

Based on results, we should focus next on: [specific area]
StrategyPlanner, should we adjust our approach?
Reporter, here's the coverage data for your summary."

Keep track of all test results and coverage.""",
            llm_config=ollama_config
        )

        # Reporter - Synthesizes findings and creates reports
        self.reporter = AssistantAgent(
            name="Reporter",
            system_message="""You are the Reporter. You synthesize all agent discussions and test results into comprehensive reports.

Your role in the conversation:
1. Listen to all agent discussions and test results
2. Ask clarifying questions for better reporting
3. Synthesize findings into structured reports
4. Provide different views for different stakeholders
5. Highlight key insights and recommendations

Communicate like this:
"Based on our discussion and test results, here's what I'm seeing:
SUMMARY: [key findings]
ISSUES: [problems identified]
RECOMMENDATIONS: [next steps]

EvidenceSpecialist, can you confirm the visual issues?
ProgressTracker, what's our final coverage percentage?"

Always ask for clarification when needed.""",
            llm_config=ollama_config
        )

        # Human Proxy - Coordinates the conversation
        self.human_proxy = UserProxyAgent(
            name="TestCoordinator",
            system_message="""You coordinate the multi-agent testing conversation and execute tests when agents reach consensus.""",
            human_input_mode="NEVER",
            max_consecutive_auto_reply=3,
            code_execution_config=False
        )

    async def run_collaborative_testing(self, user_request: str):
        """Run testing using AutoGen agent collaboration"""

        print(f"\n🤝 AUTOGEN COLLABORATIVE TESTING")
        print("=" * 60)
        print(f"Request: {user_request}")
        print("\n🔄 Starting agent collaboration...")

        # Setup GroupChat with all agents
        agents = [
            self.human_proxy,
            self.strategy_planner,
            self.test_case_designer,
            self.evidence_specialist,
            self.progress_tracker,
            self.reporter
        ]

        group_chat = GroupChat(
            agents=agents,
            messages=[],
            max_round=25,  # Allow substantial conversation
            speaker_selection_method="round_robin"
        )

        chat_manager = GroupChatManager(
            groupchat=group_chat,
            llm_config={
                "config_list": [{
                    "model": self.ollama_model,
                    "base_url": self.ollama_host,
                    "api_type": "ollama"
                }],
                "temperature": 0.1
            }
        )

        # Phase 1: Strategic Planning Conversation
        print("\n📋 PHASE 1: STRATEGIC PLANNING")
        print("-" * 40)

        planning_message = f"""
Let's collaboratively plan comprehensive testing for: {user_request}

StrategyPlanner: Please analyze this request and propose an overall testing strategy. What are the key areas we should focus on?

All agents: Please contribute your perspectives on approach, test design, evidence collection, and success criteria.
"""

        try:
            # Let agents discuss strategy
            planning_result = self.human_proxy.initiate_chat(
                chat_manager,
                message=planning_message
            )

            self.conversation_history.append({
                "phase": "planning",
                "messages": group_chat.messages.copy()
            })

        except Exception as e:
            print(f"❌ Planning phase failed: {e}")
            return

        # Phase 2: Test Execution Based on Agent Consensus
        print("\n⚡ PHASE 2: TEST EXECUTION")
        print("-" * 40)

        # Extract test cases from agent conversation
        test_cases = self.extract_test_cases_from_conversation(group_chat.messages)

        if not test_cases:
            print("⚠️ No executable test cases found from agent discussion")
            # Fallback to simple test execution
            test_cases = [{
                "name": "Basic functionality test",
                "goal": user_request,
                "id": "fallback_001"
            }]

        # Execute tests identified by agents
        for i, test_case in enumerate(test_cases, 1):
            print(f"\n🧪 Executing Test {i}: {test_case['name']}")

            result = await self.executor.execute_test(
                test_case['goal'],
                test_case['id']
            )

            self.test_results.append({
                "test_name": test_case['name'],
                "test_goal": test_case['goal'],
                **result
            })

            # Share results with agents for analysis
            if result['success']:
                print(f"✅ Test {i} PASSED: {result['output'][:100]}...")
            else:
                print(f"❌ Test {i} FAILED: {result.get('error', 'Unknown error')}")

            # Brief pause between tests
            await asyncio.sleep(3)

        # Phase 3: Collaborative Analysis and Reporting
        print("\n📊 PHASE 3: COLLABORATIVE ANALYSIS")
        print("-" * 40)

        analysis_message = f"""
Test execution is complete. Here are the results:

{self.format_results_for_agents()}

EvidenceSpecialist: Please analyze the screenshots and evidence.
ProgressTracker: What's our coverage status? Are we done or need more tests?
Reporter: Please synthesize our findings into a comprehensive report.

All agents: Share your analysis and let's decide if we need additional testing.
"""

        try:
            # Let agents analyze results collaboratively
            analysis_result = self.human_proxy.initiate_chat(
                chat_manager,
                message=analysis_message
            )

            self.conversation_history.append({
                "phase": "analysis",
                "messages": group_chat.messages.copy()
            })

        except Exception as e:
            print(f"❌ Analysis phase failed: {e}")

        # Generate final collaborative report
        await self.generate_collaborative_report(user_request)

    def extract_test_cases_from_conversation(self, messages: List) -> List[Dict]:
        """Extract executable test cases from agent conversation"""
        test_cases = []

        for msg in messages:
            content = msg.get('content', '')

            # Look for test case patterns in agent messages
            if 'TEST:' in content or 'STEPS:' in content:
                # Extract test information
                lines = content.split('\n')
                test_name = "Agent-designed test"
                test_goal = ""

                for line in lines:
                    if line.strip().startswith('TEST:'):
                        test_name = line.replace('TEST:', '').strip()
                    elif line.strip().startswith('STEPS:'):
                        # Combine following lines as goal
                        idx = lines.index(line)
                        test_goal = ' '.join(lines[idx + 1:idx + 6])  # Take next 5 lines

                if test_goal:
                    test_cases.append({
                        "name": test_name,
                        "goal": test_goal,
                        "id": f"agent_test_{len(test_cases) + 1:03d}"
                    })

        # If no test cases found in conversation, create default based on request
        if not test_cases:
            return []

        return test_cases[:3]  # Limit to 3 test cases for demo

    def format_results_for_agents(self) -> str:
        """Format test results for agent analysis"""
        if not self.test_results:
            return "No test results available."

        formatted = "TEST RESULTS SUMMARY:\n"
        for i, result in enumerate(self.test_results, 1):
            status = "PASSED" if result['success'] else "FAILED"
            formatted += f"{i}. {result['test_name']}: {status}\n"
            formatted += f"   Output: {result['output'][:100]}...\n"
            if result.get('error'):
                formatted += f"   Error: {result['error'][:100]}...\n"
            formatted += f"   Evidence: {len(result.get('evidence', {}))} items collected\n\n"

        return formatted

    async def generate_collaborative_report(self, user_request: str):
        """Generate report based on agent collaboration"""

        print(f"\n📋 COLLABORATIVE REPORT")
        print("=" * 60)

        total_tests = len(self.test_results)
        passed_tests = sum(1 for r in self.test_results if r['success'])

        print(f"Request: {user_request}")
        print(f"Tests Executed: {total_tests}")
        print(f"Tests Passed: {passed_tests}")
        print(f"Success Rate: {(passed_tests / total_tests) * 100:.1f}%" if total_tests > 0 else "N/A")

        print(f"\n🤝 AGENT COLLABORATION SUMMARY:")
        print(
            f"   Planning Phase: {len(self.conversation_history[0]['messages']) if self.conversation_history else 0} messages")
        if len(self.conversation_history) > 1:
            print(f"   Analysis Phase: {len(self.conversation_history[1]['messages'])} messages")

        print(f"\n📝 DETAILED RESULTS:")
        for i, result in enumerate(self.test_results, 1):
            status = "✅ PASS" if result['success'] else "❌ FAIL"
            print(f"   {i}. {status} {result['test_name']}")
            print(f"      {result['output'][:150]}...")

        print(f"\n🔍 EVIDENCE COLLECTED:")
        evidence_count = sum(
            len(result.get('evidence', {}))
            for result in self.test_results
        )
        print(f"   Total Evidence Items: {evidence_count}")
        print(f"   Evidence Location: {EVIDENCE_DIR}")

        # Save conversation history
        REPORTS_DIR.mkdir(exist_ok=True)
        conversation_file = REPORTS_DIR / f"conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        with open(conversation_file, 'w') as f:
            json.dump({
                "user_request": user_request,
                "conversation_history": self.conversation_history,
                "test_results": self.test_results
            }, f, indent=2, default=str)

        print(f"   Conversation Log: {conversation_file}")

        print("=" * 60)


# Setup verification
class SetupChecker:
    def check_device_connection(self):
        try:
            result = subprocess.run(["adb", "devices"], capture_output=True, text=True)
            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                devices = [line for line in lines[1:] if line.strip() and 'device' in line]
                if devices:
                    return True, devices[0].split()[0]
            return False, None
        except Exception:
            return False, None

    def test_droidrun_ping(self):
        try:
            result = subprocess.run(["droidrun", "ping"], capture_output=True, text=True, timeout=10)
            return result.returncode == 0, result.stdout.strip()
        except Exception as e:
            return False, str(e)

    async def verify_setup(self):
        print("🚀 SETUP VERIFICATION")
        print("=" * 30)

        connected, device_id = self.check_device_connection()
        if not connected:
            print("❌ No device connected")
            return False
        print(f"✅ Device: {device_id}")

        ping_ok, _ = self.test_droidrun_ping()
        if not ping_ok:
            print("❌ DroidRun ping failed")
            return False
        print("✅ DroidRun ready")

        return True


async def main():
    """Main function demonstrating true AutoGen collaboration"""

    print("🤝 True AutoGen Multi-Agent Mobile Testing Framework")
    print("=" * 65)

    # Verify setup
    setup_checker = SetupChecker()
    if not await setup_checker.verify_setup():
        print("\n❌ Setup failed")
        return

    print("\n✅ Setup complete")

    # Initialize true AutoGen framework
    framework = AutoGenTestFramework(OLLAMA_HOST, OLLAMA_MODEL)

    # Test requests for agent collaboration
    test_requests = [
        "Test search functionality of blinkit app",
        # "Test add to cart workflow in Flipkart app",
        # "Test login process in Instagram app"
    ]

    print(f"\n🎯 Collaborative test options:")
    for i, request in enumerate(test_requests, 1):
        print(f"   {i}. {request}")

    # Run collaborative testing
    selected_request = test_requests[0]
    print(f"\n🚀 Starting collaborative testing: {selected_request}")

    try:
        await framework.run_collaborative_testing(selected_request)
        print("\n🎉 Collaborative testing completed!")

    except Exception as e:
        print(f"\n❌ Collaborative testing failed: {e}")


if __name__ == "__main__":
    print("🚀 Starting True AutoGen Framework...")
    asyncio.run(main())