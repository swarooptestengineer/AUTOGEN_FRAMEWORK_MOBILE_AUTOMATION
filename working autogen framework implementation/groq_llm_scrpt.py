#!/usr/bin/env python3
"""
Enhanced AutoGen Multi-Agent Mobile Testing Framework with Groq API
=================================================================
Modifications:
- Replaced Google Gemini API with Groq API
- Updated LLM configuration for Groq models
- Maintained all other enhanced features
"""

import asyncio
import os
import sys
import subprocess
import json
import re
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging
from autogen import AssistantAgent, UserProxyAgent, GroupChat, GroupChatManager
from droidrun import AdbTools, DroidAgent
from groq import Groq

# Enhanced Configuration with Groq API
GROQ_API_KEY = ""  # Your Groq API key
GROQ_MODEL = "openai/gpt-oss-20b"  # GPT OSS 20B model
EVIDENCE_DIR = Path("./evidence")
REPORTS_DIR = Path("./reports")
LOGS_DIR = Path("./logs")

# Create directories
for directory in [EVIDENCE_DIR, REPORTS_DIR, LOGS_DIR]:
    directory.mkdir(exist_ok=True)

# Setup logging with proper encoding
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOGS_DIR / f"autogen_testing_{datetime.now().strftime('%Y%m%d')}.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class TestCase:
    """Structured test case representation"""
    name: str
    goal: str
    steps: List[str]
    expected_outcome: str
    priority: str = "medium"
    test_id: str = ""
    evidence_requirements: List[str] = None

    def __post_init__(self):
        if not self.test_id:
            self.test_id = f"test_{hash(self.name) % 10000:04d}"
        if self.evidence_requirements is None:
            self.evidence_requirements = ["pre_screenshot", "post_screenshot"]


@dataclass
class TestResult:
    """Enhanced test result structure"""
    test_case: TestCase
    success: bool
    output: str
    error: Optional[str] = None
    execution_time: float = 0
    evidence: Dict = None
    performance_metrics: Dict = None

    def __post_init__(self):
        if self.evidence is None:
            self.evidence = {}
        if self.performance_metrics is None:
            self.performance_metrics = {}


class GroqLLMWrapper:
    """Wrapper class to make Groq client compatible with DroidAgent"""

    def __init__(self, api_key: str, model: str):
        try:
            self.client = Groq(api_key=api_key)
        except Exception as e:
            logger.error(f"Error initializing Groq client: {e}")
            raise

        self.model = model
        self.class_name = f"GroqLLM_{model.replace('-', '_').replace('/', '_').replace('.', '_')}"
        self.metadata = {"model": model, "provider": "groq"}

    def __call__(self, prompt: str, **kwargs) -> str:
        """Make the wrapper callable - required by DroidAgent"""
        return self.complete(prompt, **kwargs)

    def complete(self, prompt: str, **kwargs) -> str:
        """Complete method for compatibility with DroidAgent"""
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=kwargs.get('temperature', 0.7),  # Reduced for more focused responses
                max_completion_tokens=min(kwargs.get('max_tokens', 4000), 4000),  # Reduced to stay within limits
                top_p=kwargs.get('top_p', 1),
                reasoning_effort=kwargs.get('reasoning_effort', "medium"),
                stream=False,
                stop=None
            )
            return completion.choices[0].message.content
        except Exception as e:
            logger.error(f"Groq API error: {e}")
            return f"Error: {str(e)}"

    def chat(self, messages, **kwargs):
        """Chat method for compatibility - alternative interface"""
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=kwargs.get('temperature', 0.7),
                max_completion_tokens=min(kwargs.get('max_tokens', 4000), 4000),
                top_p=kwargs.get('top_p', 1),
                reasoning_effort=kwargs.get('reasoning_effort', "medium"),
                stream=False,
                stop=None
            )
            return completion.choices[0].message.content
        except Exception as e:
            logger.error(f"Groq API error in chat: {e}")
            return f"Error: {str(e)}"

    def __str__(self):
        return f"GroqLLM({self.model})"

    def __repr__(self):
        return f"GroqLLMWrapper(model='{self.model}')"


class EnhancedDroidRunExecutor:
    """Enhanced DroidRun execution with Groq API integration"""

    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model
        self.tools = AdbTools()
        self.llm = GroqLLMWrapper(api_key, model)

    async def execute_test(self, test_case: TestCase) -> TestResult:
        """Execute test with comprehensive result tracking"""
        logger.info(f"Executing test: {test_case.name}")

        try:
            # Pre-execution evidence
            pre_evidence = await self._collect_pre_evidence(test_case)

            # Execute test with timeout
            start_time = datetime.now()

            agent = DroidAgent(
                goal=test_case.goal,
                llm=self.llm,
                tools=self.tools
            )

            # Execute with timeout protection
            try:
                result = await asyncio.wait_for(
                    agent.run(),
                    timeout=300  # 5 minutes max
                )
            except asyncio.TimeoutError:
                raise Exception("Test execution timed out after 5 minutes")

            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds()

            # Post-execution evidence
            post_evidence = await self._collect_post_evidence(test_case)

            # Combine evidence
            evidence = {**pre_evidence, **post_evidence}

            # Performance metrics
            performance_metrics = {
                "execution_time": execution_time,
                "memory_usage": await self._get_memory_usage(),
                "cpu_usage": await self._get_cpu_usage()
            }

            return TestResult(
                test_case=test_case,
                success=result.get('success', False),
                output=result.get('output', 'No output'),
                error=result.get('error'),
                execution_time=execution_time,
                evidence=evidence,
                performance_metrics=performance_metrics
            )

        except Exception as e:
            logger.error(f"Test execution failed: {e}")
            return TestResult(
                test_case=test_case,
                success=False,
                output="",
                error=str(e),
                execution_time=0,
                evidence=await self._collect_error_evidence(test_case),
                performance_metrics={}
            )

    async def _collect_pre_evidence(self, test_case: TestCase) -> Dict:
        """Collect evidence before test execution"""
        evidence = {}

        if "pre_screenshot" in test_case.evidence_requirements:
            evidence["pre_screenshot"] = await self.capture_screenshot(f"{test_case.test_id}_before")

        if "app_state" in test_case.evidence_requirements:
            evidence["pre_app_state"] = await self._get_app_state()

        if "device_logs" in test_case.evidence_requirements:
            evidence["pre_logs"] = await self._capture_device_logs()

        return evidence

    async def _collect_post_evidence(self, test_case: TestCase) -> Dict:
        """Collect evidence after test execution"""
        evidence = {}

        if "post_screenshot" in test_case.evidence_requirements:
            evidence["post_screenshot"] = await self.capture_screenshot(f"{test_case.test_id}_after")

        if "app_state" in test_case.evidence_requirements:
            evidence["post_app_state"] = await self._get_app_state()

        if "device_logs" in test_case.evidence_requirements:
            evidence["post_logs"] = await self._capture_device_logs()

        return evidence

    async def _collect_error_evidence(self, test_case: TestCase) -> Dict:
        """Collect evidence when test fails"""
        return {
            "error_screenshot": await self.capture_screenshot(f"{test_case.test_id}_error"),
            "error_logs": await self._capture_device_logs(),
            "device_state": await self._get_device_state()
        }

    async def capture_screenshot(self, filename: str) -> Optional[str]:
        """Enhanced screenshot capture with retry logic"""
        max_retries = 3
        for attempt in range(max_retries):
            try:
                filepath = EVIDENCE_DIR / f"{filename}.png"

                result = subprocess.run([
                    "adb", "exec-out", "screencap", "-p"
                ], capture_output=True, timeout=10)

                if result.returncode == 0 and result.stdout:
                    with open(filepath, 'wb') as f:
                        f.write(result.stdout)
                    logger.info(f"Screenshot saved: {filepath}")
                    return str(filepath)

                if attempt < max_retries - 1:
                    await asyncio.sleep(2)  # Wait before retry

            except Exception as e:
                logger.warning(f"Screenshot attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(2)

        logger.error(f"Failed to capture screenshot after {max_retries} attempts")
        return None

    async def _get_app_state(self) -> Dict:
        """Get current app state information"""
        try:
            result = subprocess.run([
                "adb", "shell", "dumpsys", "activity", "activities"
            ], capture_output=True, text=True, timeout=10)

            if result.returncode == 0:
                return {"activity_dump": result.stdout[:1000]}  # Truncate for storage
        except Exception as e:
            logger.warning(f"Failed to get app state: {e}")

        return {}

    async def _capture_device_logs(self) -> Dict:
        """Capture recent device logs"""
        try:
            result = subprocess.run([
                "adb", "logcat", "-d", "-t", "100"
            ], capture_output=True, text=True, timeout=15)

            if result.returncode == 0:
                return {"recent_logs": result.stdout[-2000:]}  # Last 2000 chars
        except Exception as e:
            logger.warning(f"Failed to capture logs: {e}")

        return {}

    async def _get_device_state(self) -> Dict:
        """Get overall device state"""
        try:
            # Battery info
            battery_result = subprocess.run([
                "adb", "shell", "dumpsys", "battery"
            ], capture_output=True, text=True, timeout=5)

            return {
                "battery_info": battery_result.stdout[:500] if battery_result.returncode == 0 else "unavailable"
            }
        except Exception:
            return {}

    async def _get_memory_usage(self) -> float:
        """Get current memory usage"""
        try:
            result = subprocess.run([
                "adb", "shell", "cat", "/proc/meminfo"
            ], capture_output=True, text=True, timeout=5)

            if result.returncode == 0:
                # Parse memory info
                for line in result.stdout.split('\n'):
                    if 'MemAvailable:' in line:
                        return float(line.split()[1]) / 1024  # Convert to MB
        except Exception:
            pass

        return 0.0

    async def _get_cpu_usage(self) -> float:
        """Get current CPU usage"""
        try:
            result = subprocess.run([
                "adb", "shell", "top", "-n", "1"
            ], capture_output=True, text=True, timeout=5)

            if result.returncode == 0:
                # Parse CPU usage from top output
                lines = result.stdout.split('\n')
                for line in lines[:10]:  # Check first 10 lines
                    if '%cpu' in line.lower():
                        # Extract CPU percentage
                        numbers = re.findall(r'\d+\.?\d*', line)
                        if numbers:
                            return float(numbers[0])
        except Exception:
            pass

        return 0.0


class EnhancedAutoGenTestFramework:
    """Enhanced AutoGen framework with Groq API integration"""

    def __init__(self, groq_api_key: str, model: str):
        self.groq_api_key = groq_api_key
        self.model = model
        self.executor = EnhancedDroidRunExecutor(groq_api_key, model)
        self.test_results: List[TestResult] = []
        self.conversation_history = []
        self.setup_agents()

    def setup_agents(self):
        """Setup enhanced AutoGen agents with Groq configuration"""

        groq_config = {
            "config_list": [{
                "model": self.model,
                "api_key": self.groq_api_key,
                "base_url": "https://api.groq.com/openai/v1",
                "api_type": "openai",
                "price": [0.0001, 0.0002]  # [prompt_price_per_1k, completion_price_per_1k] - estimated pricing
            }],
            "temperature": 0.3,
            "timeout": 120,
            "max_tokens": 2000  # Reduced to prevent token limit issues
        }

        # Enhanced Strategy Planner
        self.strategy_planner = AssistantAgent(
            name="StrategyPlanner",
            system_message="""You are the Test Strategy Planner. You create comprehensive testing strategies for mobile applications.

RESPONSIBILITIES:
1. Analyze user requests and identify key testing areas
2. Propose testing phases with clear priorities
3. Consider edge cases and error scenarios
4. Adapt strategy based on agent feedback
5. Ensure comprehensive coverage

COMMUNICATION STYLE:
- Start with "STRATEGY ANALYSIS:"
- Break down features into testable components
- Assign priority levels (HIGH/MEDIUM/LOW)
- Always engage other agents for input
- Ask specific questions to other agents

Example response:
"STRATEGY ANALYSIS: For testing [feature], I identify these key areas:
HIGH PRIORITY: [critical paths]
MEDIUM PRIORITY: [standard flows] 
LOW PRIORITY: [edge cases]

TestCaseDesigner: Can you create detailed scenarios for the high priority items?
EvidenceSpecialist: What evidence should we collect for error scenarios?"

Always end with questions to other agents.""",
            llm_config=groq_config
        )

        # Enhanced Test Case Designer
        self.test_case_designer = AssistantAgent(
            name="TestCaseDesigner",
            system_message="""You are the Test Case Designer. You create detailed, executable test cases.

RESPONSIBILITIES:
1. Convert strategy into specific test cases
2. Define clear steps and expected outcomes
3. Specify evidence collection requirements
4. Consider test data and preconditions
5. Collaborate on test coverage

COMMUNICATION STYLE:
- Use structured format for test cases
- Include detailed steps (10-15 actions minimum)
- Specify clear success criteria
- Always ask other agents for input

Test case format:
"TEST CASE DESIGN:
NAME: [descriptive name]
PRIORITY: [HIGH/MEDIUM/LOW]
GOAL: [what we're testing]
STEPS: 
1. [specific action]
2. [specific action]
...
EXPECTED: [clear success criteria]
EVIDENCE: [what to capture]

EvidenceSpecialist: Is this evidence sufficient?
ProgressTracker: Does this cover the identified gaps?"

Always include evidence requirements and seek validation.""",
            llm_config=groq_config
        )

        # Enhanced Evidence Specialist
        self.evidence_specialist = AssistantAgent(
            name="EvidenceSpecialist",
            system_message="""You are the Evidence Specialist. You define comprehensive evidence collection and analysis.

RESPONSIBILITIES:
1. Specify evidence requirements for each test
2. Analyze collected screenshots and logs
3. Identify visual and functional issues
4. Recommend additional evidence collection
5. Provide evidence-based insights

COMMUNICATION STYLE:
- Be specific about evidence types needed
- Analyze visual evidence in detail
- Identify anomalies and issues
- Provide actionable insights

Evidence specification format:
"EVIDENCE REQUIREMENTS:
SCREENSHOTS: [when to capture]
LOGS: [what types needed]
PERFORMANCE: [metrics to track]
STATE: [app/device state info]

ANALYSIS FINDINGS:
✅ Working correctly: [observations]
❌ Issues identified: [specific problems]
⚠️ Concerns: [potential issues]

Reporter: These findings indicate [summary for reporting]"

Always provide specific, actionable evidence guidance.""",
            llm_config=groq_config
        )

        # Enhanced Progress Tracker
        self.progress_tracker = AssistantAgent(
            name="ProgressTracker",
            system_message="""You are the Progress Tracker. You monitor test coverage and completion status.

RESPONSIBILITIES:
1. Track test execution progress
2. Monitor coverage across different test areas
3. Identify testing gaps
4. Recommend next test priorities
5. Decide when testing is complete

COMMUNICATION STYLE:
- Provide clear coverage status
- Use visual indicators (✅❌⚠️)
- Be specific about gaps and next steps
- Make data-driven recommendations

Progress reporting format:
"COVERAGE STATUS:
✅ COMPLETED: [areas with good coverage]
⚠️ PARTIAL: [areas with some coverage]
❌ MISSING: [untested areas]

STATISTICS:
- Total tests planned: X
- Tests executed: Y
- Success rate: Z%
- Critical gaps: [list]

RECOMMENDATION: 
Based on results, we should [specific next action]
Priority focus: [specific area]

StrategyPlanner: Should we adjust our approach based on these results?"

Always provide quantified progress and clear recommendations.""",
            llm_config=groq_config
        )

        # Enhanced Reporter
        self.reporter = AssistantAgent(
            name="Reporter",
            system_message="""You are the Reporter. You synthesize all findings into comprehensive, actionable reports.

RESPONSIBILITIES:
1. Analyze all agent discussions and test results
2. Create structured reports for different audiences
3. Highlight critical issues and recommendations
4. Provide executive summaries and technical details
5. Ensure all findings are properly documented

COMMUNICATION STYLE:
- Structure information clearly
- Separate technical details from summaries
- Provide actionable recommendations
- Reference specific evidence and data

Report format:
"COMPREHENSIVE TEST REPORT:

EXECUTIVE SUMMARY:
- Feature status: [overall assessment]
- Critical issues: [high priority problems]
- Recommendations: [key actions needed]

DETAILED FINDINGS:
[organized by test area]

EVIDENCE SUMMARY:
[reference key evidence]

NEXT STEPS:
[prioritized action items]

All agents: Please confirm the accuracy of findings in your areas."

Always create multiple views of the same information for different stakeholders.""",
            llm_config=groq_config
        )

        # Human Proxy with better coordination
        self.human_proxy = UserProxyAgent(
            name="TestCoordinator",
            system_message="""You coordinate the multi-agent testing process and execute tests when agents reach consensus.""",
            human_input_mode="NEVER",
            max_consecutive_auto_reply=5,
            code_execution_config=False
        )

    async def run_collaborative_testing(self, user_request: str):
        """Enhanced collaborative testing with better flow management"""

        logger.info(f"Starting collaborative testing: {user_request}")
        print(f"\n🤝 ENHANCED AUTOGEN COLLABORATIVE TESTING (Groq API)")
        print("=" * 65)
        print(f"Request: {user_request}")
        print(f"Model: {self.model}")

        # Setup GroupChat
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
            max_round=15,  # Reduced from 30 to prevent token accumulation
            speaker_selection_method="round_robin",
            allow_repeat_speaker=False
        )

        chat_manager = GroupChatManager(
            groupchat=group_chat,
            llm_config={
                "config_list": [{
                    "model": self.model,
                    "api_key": self.groq_api_key,
                    "base_url": "https://api.groq.com/openai/v1",
                    "api_type": "openai"
                }],
                "temperature": 0.1,
                "timeout": 120
            }
        )

        # Phase 1: Strategic Planning
        await self._run_planning_phase(chat_manager, user_request, group_chat)

        # Phase 2: Test Execution
        await self._run_execution_phase(group_chat)

        # Phase 3: Analysis and Reporting
        await self._run_analysis_phase(chat_manager, group_chat)

        # Phase 4: Final Report Generation
        await self._generate_comprehensive_report(user_request)

    async def _run_planning_phase(self, chat_manager, user_request: str, group_chat):
        """Run the strategic planning phase with shorter messages to avoid token limits"""
        print(f"\n📋 PHASE 1: STRATEGIC PLANNING")
        print("-" * 45)

        # Use shorter, focused message to stay within token limits
        planning_message = f"""
TESTING REQUEST: {user_request}

StrategyPlanner: Analyze this request. What are the key testing areas and priorities?

TestCaseDesigner: What test scenarios should we create?

EvidenceSpecialist: What evidence should we collect?

Let's start with focused responses to avoid token limits.
"""

        try:
            await self.human_proxy.a_initiate_chat(
                chat_manager,
                message=planning_message
            )

            self.conversation_history.append({
                "phase": "planning",
                "messages": group_chat.messages.copy(),
                "timestamp": datetime.now()
            })

            logger.info("Planning phase completed successfully")

        except Exception as e:
            logger.error(f"Planning phase failed: {e}")
            print(f"❌ Planning phase error: {e}")
            # Continue anyway with fallback planning

    async def _run_execution_phase(self, group_chat):
        """Run the test execution phase"""
        print(f"\n⚡ PHASE 2: TEST EXECUTION")
        print("-" * 45)

        # Extract test cases from conversation
        test_cases = self._extract_enhanced_test_cases(group_chat.messages)

        if not test_cases:
            logger.warning("No test cases found in agent conversation, creating fallback")
            # Create a comprehensive fallback test case
            test_cases = [TestCase(
                name="Comprehensive functionality test",
                goal="Test the main functionality and user flows of the requested feature",
                steps=[
                    "Launch the application",
                    "Navigate to the main feature",
                    "Test primary user actions",
                    "Verify expected outcomes",
                    "Test error scenarios"
                ],
                expected_outcome="Feature works as expected without errors",
                priority="HIGH",
                evidence_requirements=["pre_screenshot", "post_screenshot", "device_logs"]
            )]

        logger.info(f"Executing {len(test_cases)} test cases")

        # Execute each test case
        for i, test_case in enumerate(test_cases, 1):
            print(f"\n🧪 Executing Test {i}/{len(test_cases)}: {test_case.name}")
            print(f"   Priority: {test_case.priority}")
            print(f"   Goal: {test_case.goal[:100]}...")

            result = await self.executor.execute_test(test_case)
            self.test_results.append(result)

            # Report immediate results
            if result.success:
                print(f"✅ Test {i} PASSED ({result.execution_time:.1f}s)")
                print(f"   Output: {result.output[:100]}...")
            else:
                print(f"❌ Test {i} FAILED ({result.execution_time:.1f}s)")
                print(f"   Error: {result.error[:100] if result.error else 'Unknown error'}...")

            # Evidence collection summary
            evidence_count = len(result.evidence)
            print(f"   Evidence: {evidence_count} items collected")

            # Brief pause between tests
            await asyncio.sleep(2)

        logger.info(f"Test execution completed: {len(self.test_results)} tests executed")

    async def _run_analysis_phase(self, chat_manager, group_chat):
        """Run the collaborative analysis phase"""
        print(f"\n📊 PHASE 3: COLLABORATIVE ANALYSIS")
        print("-" * 45)

        # Prepare comprehensive results summary for agents
        results_summary = self._prepare_results_summary()

        analysis_message = f"""
TEST EXECUTION COMPLETED - COLLABORATIVE ANALYSIS NEEDED

{results_summary}

Now let's analyze these results together:

EvidenceSpecialist: Please analyze the collected evidence (screenshots, logs, performance data). What issues or successes do you identify? Are there any visual anomalies or performance concerns?

ProgressTracker: Based on these results, what's our coverage status? Have we adequately tested the requested functionality? Are there critical gaps that need additional testing?

StrategyPlanner: Do these results align with our original strategy? Should we adjust our approach or add additional test scenarios?

TestCaseDesigner: Based on the results, are there additional test cases we should consider? Any edge cases we missed?

Reporter: What are the key findings and recommendations that should be highlighted in our final report?

Let's work together to thoroughly analyze these results and determine our next steps.
"""

        try:
            await self.human_proxy.a_initiate_chat(
                chat_manager,
                message=analysis_message
            )

            self.conversation_history.append({
                "phase": "analysis",
                "messages": group_chat.messages.copy(),
                "timestamp": datetime.now()
            })

            logger.info("Analysis phase completed successfully")

        except Exception as e:
            logger.error(f"Analysis phase failed: {e}")
            print(f"❌ Analysis phase error: {e}")

    def _extract_enhanced_test_cases(self, messages: List) -> List[TestCase]:
        """Enhanced test case extraction from agent conversations"""
        test_cases = []

        for msg in messages:
            content = msg.get('content', '').upper()  # Case insensitive matching

            # Look for structured test case patterns
            if 'TEST CASE DESIGN:' in content or ('NAME:' in content and 'STEPS:' in content):
                test_case = self._parse_structured_test_case(msg.get('content', ''))
                if test_case:
                    test_cases.append(test_case)

            # Look for test suggestions in natural language
            elif any(keyword in content for keyword in ['TEST', 'SCENARIO', 'VERIFY', 'CHECK']):
                test_case = self._parse_natural_language_test(msg.get('content', ''))
                if test_case:
                    test_cases.append(test_case)

        # Remove duplicates and limit to most important tests
        unique_test_cases = []
        seen_names = set()

        for test_case in test_cases:
            if test_case.name not in seen_names:
                unique_test_cases.append(test_case)
                seen_names.add(test_case.name)

        # Sort by priority and limit to top 5 tests
        priority_order = {'HIGH': 0, 'MEDIUM': 1, 'LOW': 2}
        unique_test_cases.sort(key=lambda x: priority_order.get(x.priority, 1))

        return unique_test_cases[:5]

    def _parse_structured_test_case(self, content: str) -> Optional[TestCase]:
        """Parse structured test case format"""
        try:
            lines = content.split('\n')
            test_data = {}
            current_section = None
            current_content = []

            for line in lines:
                line = line.strip()
                if ':' in line and line.split(':')[0].strip().upper() in ['NAME', 'PRIORITY', 'GOAL', 'STEPS',
                                                                          'EXPECTED', 'EVIDENCE']:
                    if current_section:
                        test_data[current_section] = '\n'.join(current_content).strip()
                    current_section = line.split(':')[0].strip().upper()
                    current_content = [line.split(':', 1)[1].strip()]
                elif current_section:
                    current_content.append(line)

            # Add the last section
            if current_section:
                test_data[current_section] = '\n'.join(current_content).strip()

            # Create TestCase if we have minimum required fields
            if 'NAME' in test_data and ('GOAL' in test_data or 'STEPS' in test_data):
                steps = []
                if 'STEPS' in test_data:
                    steps = [s.strip() for s in test_data['STEPS'].split('\n') if s.strip()]

                evidence_reqs = ["pre_screenshot", "post_screenshot"]
                if 'EVIDENCE' in test_data:
                    evidence_text = test_data['EVIDENCE'].lower()
                    if 'logs' in evidence_text:
                        evidence_reqs.append("device_logs")
                    if 'performance' in evidence_text:
                        evidence_reqs.append("performance_metrics")
                    if 'state' in evidence_text:
                        evidence_reqs.append("app_state")

                return TestCase(
                    name=test_data['NAME'],
                    goal=test_data.get('GOAL', test_data['NAME']),
                    steps=steps,
                    expected_outcome=test_data.get('EXPECTED', 'Test should complete successfully'),
                    priority=test_data.get('PRIORITY', 'MEDIUM'),
                    evidence_requirements=evidence_reqs
                )

        except Exception as e:
            logger.warning(f"Failed to parse structured test case: {e}")

        return None

    def _parse_natural_language_test(self, content: str) -> Optional[TestCase]:
        """Parse natural language test descriptions"""
        try:
            # Extract test name from content
            sentences = content.split('.')
            test_name = sentences[0][:100]  # Use first sentence as name

            # Clean up the name
            test_name = re.sub(r'[^\w\s-]', '', test_name).strip()

            if len(test_name) < 10:  # Too short to be meaningful
                return None

            # Use full content as goal
            goal = content[:500]  # Limit goal length

            # Generate basic steps
            steps = [
                "Launch the application",
                "Navigate to the relevant section",
                "Perform the test actions",
                "Verify the expected behavior",
                "Check for any errors or issues"
            ]

            return TestCase(
                name=test_name,
                goal=goal,
                steps=steps,
                expected_outcome="Feature should work as expected",
                priority="MEDIUM"
            )

        except Exception as e:
            logger.warning(f"Failed to parse natural language test: {e}")

        return None

    def _prepare_results_summary(self) -> str:
        """Prepare comprehensive results summary for agent analysis"""
        if not self.test_results:
            return "No test results available for analysis."

        total_tests = len(self.test_results)
        passed_tests = sum(1 for r in self.test_results if r.success)
        failed_tests = total_tests - passed_tests

        # Calculate average execution time
        avg_execution_time = sum(r.execution_time for r in self.test_results) / total_tests

        # Count evidence collected
        total_evidence = sum(len(r.evidence) for r in self.test_results)

        summary = f"""DETAILED TEST RESULTS SUMMARY:

OVERALL STATISTICS:
- Total Tests Executed: {total_tests}
- Tests Passed: {passed_tests}
- Tests Failed: {failed_tests}  
- Success Rate: {(passed_tests / total_tests) * 100:.1f}%
- Average Execution Time: {avg_execution_time:.1f} seconds
- Total Evidence Items: {total_evidence}

INDIVIDUAL TEST RESULTS:
"""

        for i, result in enumerate(self.test_results, 1):
            status = "PASSED" if result.success else "FAILED"
            summary += f"""
{i}. {status}: {result.test_case.name}
   Priority: {result.test_case.priority}
   Execution Time: {result.execution_time:.1f}s
   Output: {result.output[:150]}...
   Evidence Collected: {len(result.evidence)} items"""

            if not result.success and result.error:
                summary += f"\n   Error: {result.error[:100]}..."

        # Add performance summary if available
        performance_data = [r.performance_metrics for r in self.test_results if r.performance_metrics]
        if performance_data:
            memory_values = [p.get('memory_usage', 0) for p in performance_data if p.get('memory_usage')]
            cpu_values = [p.get('cpu_usage', 0) for p in performance_data if p.get('cpu_usage')]

            if memory_values:
                summary += f"\n\nPERFORMANCE INSIGHTS:\n- Average Memory Usage: {sum(memory_values) / len(memory_values):.1f} MB"
            if cpu_values:
                summary += f"\n- Average CPU Usage: {sum(cpu_values) / len(cpu_values):.1f}%"

        summary += "\n\nEVIDENCE LOCATIONS:\n"
        for result in self.test_results:
            if result.evidence:
                summary += f"- {result.test_case.name}: {list(result.evidence.keys())}\n"

        return summary

    async def _generate_comprehensive_report(self, user_request: str):
        """Generate comprehensive final report"""
        print(f"\n📋 COMPREHENSIVE COLLABORATIVE REPORT")
        print("=" * 65)

        # Basic statistics
        total_tests = len(self.test_results)
        passed_tests = sum(1 for r in self.test_results if r.success)
        failed_tests = total_tests - passed_tests

        success_rate = (passed_tests / total_tests) * 100 if total_tests > 0 else 0
        total_evidence = sum(len(r.evidence) for r in self.test_results)

        # Calculate total conversation messages
        total_messages = sum(len(phase['messages']) for phase in self.conversation_history)

        print(f"📊 EXECUTIVE SUMMARY")
        print(f"   Request: {user_request}")
        print(f"   Model: {self.model}")
        print(f"   Tests Executed: {total_tests}")
        print(f"   Success Rate: {success_rate:.1f}% ({passed_tests}/{total_tests})")
        print(f"   Evidence Items: {total_evidence}")
        print(f"   Agent Conversations: {total_messages} messages across {len(self.conversation_history)} phases")

        # Detailed results by priority
        print(f"\n🎯 RESULTS BY PRIORITY")
        priority_results = {}
        for result in self.test_results:
            priority = result.test_case.priority
            if priority not in priority_results:
                priority_results[priority] = {'passed': 0, 'failed': 0, 'total': 0}

            priority_results[priority]['total'] += 1
            if result.success:
                priority_results[priority]['passed'] += 1
            else:
                priority_results[priority]['failed'] += 1

        for priority in ['HIGH', 'MEDIUM', 'LOW']:
            if priority in priority_results:
                stats = priority_results[priority]
                rate = (stats['passed'] / stats['total']) * 100
                print(f"   {priority}: {rate:.1f}% ({stats['passed']}/{stats['total']})")

        # Test execution details
        print(f"\n🧪 DETAILED TEST RESULTS")
        for i, result in enumerate(self.test_results, 1):
            status = "✅ PASS" if result.success else "❌ FAIL"
            priority_icon = "🔴" if result.test_case.priority == "HIGH" else "🟡" if result.test_case.priority == "MEDIUM" else "🟢"

            print(f"   {i}. {status} {priority_icon} {result.test_case.name}")
            print(f"      Goal: {result.test_case.goal[:100]}...")
            print(f"      Time: {result.execution_time:.1f}s | Evidence: {len(result.evidence)} items")

            if result.success:
                print(f"      Result: {result.output[:120]}...")
            else:
                print(f"      Error: {result.error[:120] if result.error else 'Unknown error'}...")

        # Performance insights
        print(f"\n⚡ PERFORMANCE INSIGHTS")
        total_time = sum(r.execution_time for r in self.test_results)
        avg_time = total_time / total_tests if total_tests > 0 else 0

        print(f"   Total Execution Time: {total_time:.1f} seconds")
        print(f"   Average Test Time: {avg_time:.1f} seconds")
        print(f"   Fastest Test: {min(r.execution_time for r in self.test_results):.1f}s")
        print(f"   Slowest Test: {max(r.execution_time for r in self.test_results):.1f}s")

        # Evidence summary
        print(f"\n🔍 EVIDENCE COLLECTION SUMMARY")
        evidence_types = {}
        for result in self.test_results:
            for evidence_type in result.evidence.keys():
                evidence_types[evidence_type] = evidence_types.get(evidence_type, 0) + 1

        for evidence_type, count in sorted(evidence_types.items()):
            print(f"   {evidence_type}: {count} instances")

        print(f"   Evidence Storage: {EVIDENCE_DIR}")

        # Agent collaboration insights
        print(f"\n🤝 AGENT COLLABORATION INSIGHTS")

        agent_participation = {}
        for phase in self.conversation_history:
            phase_name = phase['phase'].title()
            messages = phase.get('messages', [])
            print(f"   {phase_name} Phase: {len(messages)} messages")

            for msg in messages:
                agent_name = msg.get('name', 'Unknown')
                if agent_name != 'TestCoordinator':  # Exclude coordinator
                    agent_participation[agent_name] = agent_participation.get(agent_name, 0) + 1

        print(f"\n   Agent Participation:")
        for agent, count in sorted(agent_participation.items()):
            print(f"      {agent}: {count} contributions")

        # Critical findings and recommendations
        print(f"\n🎯 CRITICAL FINDINGS & RECOMMENDATIONS")

        critical_failures = [r for r in self.test_results if not r.success and r.test_case.priority == "HIGH"]
        if critical_failures:
            print(f"   ⚠️ CRITICAL ISSUES:")
            for failure in critical_failures:
                print(f"      • {failure.test_case.name}: {failure.error[:80] if failure.error else 'Test failed'}...")
        else:
            print(f"   ✅ No critical failures detected")

        # Recommendations based on results
        print(f"\n   📋 RECOMMENDATIONS:")
        if failed_tests > 0:
            print(f"      • Investigate and fix {failed_tests} failing test case(s)")

        if success_rate < 80:
            print(f"      • Success rate ({success_rate:.1f}%) below recommended threshold (80%)")

        print(f"      • Review evidence in {EVIDENCE_DIR} for detailed analysis")
        print(f"      • Consider additional testing for uncovered edge cases")

        # Save comprehensive report
        await self._save_final_report(user_request, {
            'summary': {
                'user_request': user_request,
                'model': self.model,
                'total_tests': total_tests,
                'passed_tests': passed_tests,
                'failed_tests': failed_tests,
                'success_rate': success_rate,
                'total_evidence': total_evidence,
                'total_execution_time': total_time
            },
            'test_results': [self._serialize_test_result(r) for r in self.test_results],
            'conversation_history': self.conversation_history,
            'agent_participation': agent_participation,
            'priority_results': priority_results,
            'evidence_types': evidence_types
        })

        print("=" * 65)
        print(f"🎉 COLLABORATIVE TESTING COMPLETED SUCCESSFULLY!")

    def _serialize_test_result(self, result: TestResult) -> Dict:
        """Serialize TestResult for JSON storage"""
        return {
            'test_case': {
                'name': result.test_case.name,
                'goal': result.test_case.goal,
                'steps': result.test_case.steps,
                'expected_outcome': result.test_case.expected_outcome,
                'priority': result.test_case.priority,
                'test_id': result.test_case.test_id,
                'evidence_requirements': result.test_case.evidence_requirements
            },
            'success': result.success,
            'output': result.output,
            'error': result.error,
            'execution_time': result.execution_time,
            'evidence': {k: str(v) for k, v in result.evidence.items()},
            'performance_metrics': result.performance_metrics
        }

    async def _save_final_report(self, user_request: str, report_data: Dict):
        """Save comprehensive final report"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_file = REPORTS_DIR / f"collaborative_test_report_{timestamp}.json"

        try:
            with open(report_file, 'w') as f:
                json.dump(report_data, f, indent=2, default=str)

            print(f"   📄 Full Report Saved: {report_file}")
            logger.info(f"Comprehensive report saved: {report_file}")

        except Exception as e:
            logger.error(f"Failed to save report: {e}")
            print(f"   ❌ Report save failed: {e}")


class EnhancedSetupChecker:
    """Enhanced setup verification with more comprehensive checks"""

    def check_device_connection(self) -> Tuple[bool, Optional[str]]:
        """Enhanced device connection check"""
        try:
            result = subprocess.run(["adb", "devices"], capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                devices = [line for line in lines[1:] if
                           line.strip() and 'device' in line and 'unauthorized' not in line]
                if devices:
                    device_id = devices[0].split()[0]
                    return True, device_id
            return False, None
        except Exception as e:
            logger.error(f"Device connection check failed: {e}")
            return False, None

    def check_droidrun_availability(self) -> Tuple[bool, str]:
        """Check if DroidRun is available and working"""
        try:
            result = subprocess.run(["droidrun", "ping"], capture_output=True, text=True, timeout=15)
            return result.returncode == 0, result.stdout.strip() if result.stdout else "DroidRun ping succeeded"
        except FileNotFoundError:
            return False, "DroidRun not found in PATH"
        except subprocess.TimeoutExpired:
            return False, "DroidRun ping timed out"
        except Exception as e:
            return False, f"DroidRun check failed: {str(e)}"

    def check_screen_availability(self) -> Tuple[bool, str]:
        """Check if screen capture is working"""
        try:
            result = subprocess.run([
                "adb", "exec-out", "screencap", "-p"
            ], capture_output=True, timeout=10)

            if result.returncode == 0 and result.stdout:
                return True, f"Screen capture working ({len(result.stdout)} bytes)"
            else:
                return False, "Screen capture failed or returned no data"
        except Exception as e:
            return False, f"Screen capture check failed: {str(e)}"

    def check_app_access(self) -> Tuple[bool, str]:
        """Check if we can access app information"""
        try:
            result = subprocess.run([
                "adb", "shell", "pm", "list", "packages"
            ], capture_output=True, text=True, timeout=10)

            if result.returncode == 0:
                packages = len(result.stdout.split('\n'))
                return True, f"App access working ({packages} packages found)"
            else:
                return False, "Cannot access package information"
        except Exception as e:
            return False, f"App access check failed: {str(e)}"

    def check_groq_api_key(self, api_key: str, model: str) -> Tuple[bool, str]:
        """Check if Groq API key is valid"""
        try:
            client = Groq(api_key=api_key)
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "Test"}],
                max_tokens=10
            )
            return True, "Groq API key is valid"
        except Exception as e:
            return False, f"Groq API key validation failed: {str(e)}"

    async def verify_enhanced_setup(self, groq_api_key: str, model: str) -> bool:
        """Comprehensive setup verification"""
        print("🚀 ENHANCED SETUP VERIFICATION (Groq API)")
        print("=" * 50)

        all_checks_passed = True

        # Groq API key check
        groq_ok, groq_msg = self.check_groq_api_key(groq_api_key, model)
        if groq_ok:
            print(f"✅ Groq API: {groq_msg}")
        else:
            print(f"❌ Groq API: {groq_msg}")
            all_checks_passed = False

        # Device connection check
        connected, device_id = self.check_device_connection()
        if connected:
            print(f"✅ Device Connected: {device_id}")
        else:
            print("❌ No device connected or unauthorized")
            all_checks_passed = False

        # DroidRun availability check
        droidrun_ok, droidrun_msg = self.check_droidrun_availability()
        if droidrun_ok:
            print(f"✅ DroidRun: {droidrun_msg}")
        else:
            print(f"❌ DroidRun: {droidrun_msg}")
            all_checks_passed = False

        # Screen capture check
        screen_ok, screen_msg = self.check_screen_availability()
        if screen_ok:
            print(f"✅ Screen Capture: {screen_msg}")
        else:
            print(f"❌ Screen Capture: {screen_msg}")
            all_checks_passed = False

        # App access check
        app_ok, app_msg = self.check_app_access()
        if app_ok:
            print(f"✅ App Access: {app_msg}")
        else:
            print(f"⚠️ App Access: {app_msg}")
            # This is not critical, so don't fail setup

        # Directory checks
        for directory in [EVIDENCE_DIR, REPORTS_DIR, LOGS_DIR]:
            if directory.exists():
                print(f"✅ Directory: {directory}")
            else:
                print(f"❌ Directory missing: {directory}")
                all_checks_passed = False

        if all_checks_passed:
            print("\n🎉 All critical checks passed!")
        else:
            print("\n⚠️ Some checks failed - testing may not work properly")

        return all_checks_passed


async def main():
    """Enhanced main function with Groq API integration"""

    print("🤝 Enhanced AutoGen Multi-Agent Mobile Testing Framework (Groq API)")
    print("=" * 80)

    # API key validation
    if not GROQ_API_KEY or GROQ_API_KEY == "YOUR_GROQ_API_KEY":
        print("❌ Please set your GROQ_API_KEY in the configuration")
        print("   Get your API key from: https://console.groq.com/keys")
        return

    try:
        # Enhanced setup verification
        setup_checker = EnhancedSetupChecker()
        setup_success = await setup_checker.verify_enhanced_setup(GROQ_API_KEY, GROQ_MODEL)

        if not setup_success:
            print("\n❌ Critical setup issues detected")
            print("Please resolve the above issues before proceeding")
            return

        print("\n✅ Enhanced setup verification completed successfully")

        # Initialize enhanced framework with Groq
        print(f"\n🔄 Initializing enhanced AutoGen framework with Groq ({GROQ_MODEL})...")
        framework = EnhancedAutoGenTestFramework(GROQ_API_KEY, GROQ_MODEL)

        # Enhanced test request options
        test_requests = [
            "Test search functionality and filters in the Blinkit grocery delivery app",
            # "Test user registration and login flow in a mobile banking app",
            # "Test shopping cart functionality in an e-commerce mobile app",
            # "Test navigation and map features in a ride-sharing app",
            # "Test photo upload and sharing features in a social media app"
        ]

        print(f"\n🎯 Available collaborative test scenarios:")
        for i, request in enumerate(test_requests, 1):
            print(f"   {i}. {request}")

        # For demo, use the first test request
        selected_request = test_requests[0]

        print(f"\n🚀 Initiating enhanced collaborative testing...")
        print(f"Selected scenario: {selected_request}")
        print(f"Using Model: {GROQ_MODEL}")
        print("\n" + "=" * 80)

        # Run enhanced collaborative testing
        start_time = datetime.now()

        await framework.run_collaborative_testing(selected_request)

        end_time = datetime.now()
        total_duration = (end_time - start_time).total_seconds()

        print(f"\n🎉 ENHANCED COLLABORATIVE TESTING COMPLETED!")
        print(f"Model Used: {GROQ_MODEL}")
        print(f"Total Duration: {total_duration:.1f} seconds")
        print(f"Logs Available: {LOGS_DIR}")
        print(f"Reports Available: {REPORTS_DIR}")
        print(f"Evidence Available: {EVIDENCE_DIR}")

    except KeyboardInterrupt:
        print("\n\n⚠️ Testing interrupted by user")
        logger.info("Testing interrupted by user")

    except Exception as e:
        print(f"\n❌ Enhanced collaborative testing failed: {e}")
        logger.error(f"Main execution failed: {e}", exc_info=True)

        # Save error report
        error_report = {
            "error": str(e),
            "timestamp": datetime.now().isoformat(),
            "test_request": locals().get('selected_request', 'Unknown'),
            "model": GROQ_MODEL,
            "phase": "Unknown"
        }

        error_file = REPORTS_DIR / f"error_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        try:
            with open(error_file, 'w') as f:
                json.dump(error_report, f, indent=2)
            print(f"Error report saved: {error_file}")
        except Exception as save_error:
            print(f"Could not save error report: {save_error}")


if __name__ == "__main__":
    print("🚀 Starting Enhanced AutoGen Framework with Groq API...")
    logger.info("Enhanced AutoGen Framework starting with Groq API...")

    try:
        asyncio.run(main())
    except Exception as e:
        print(f"❌ Framework startup failed: {e}")
        logger.error(f"Framework startup failed: {e}", exc_info=True)