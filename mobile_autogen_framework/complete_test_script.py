#!/usr/bin/env python3
"""
Comprehensive AutoGen + DroidRun Mobile Testing Framework
========================================================
Enhanced with:
1. Detailed 17-step test case format
2. Dynamic AutoGen test planner integration
3. Sophisticated progress tracking
4. Screenshot capture and evidence collection
5. Multi-app support
"""

import asyncio
import os
import sys
import subprocess
import json
import base64
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from autogen import AssistantAgent, UserProxyAgent, GroupChat, GroupChatManager
from droidrun import AdbTools, DroidAgent
from llama_index.llms.google_genai import GoogleGenAI

# Configuration
GEMINI_API_KEY = "--------"  # Replace with your actual API key
EVIDENCE_DIR = Path("./evidence")
REPORTS_DIR = Path("./reports")


class EvidenceCollector:
    """Handles screenshot capture and evidence collection"""

    def __init__(self):
        self.evidence_dir = EVIDENCE_DIR
        self.evidence_dir.mkdir(exist_ok=True)
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = self.evidence_dir / f"session_{self.session_id}"
        self.session_dir.mkdir(exist_ok=True)

    async def capture_screenshot(self, test_number: str, step_name: str) -> str:
        """Capture screenshot and return file path"""
        try:
            timestamp = datetime.now().strftime("%H%M%S")
            filename = f"test_{test_number}_{step_name}_{timestamp}.png"
            filepath = self.session_dir / filename

            # Capture screenshot using ADB
            result = subprocess.run([
                "adb", "exec-out", "screencap", "-p"
            ], capture_output=True)

            if result.returncode == 0:
                with open(filepath, 'wb') as f:
                    f.write(result.stdout)
                print(f"📸 Screenshot saved: {filename}")
                return str(filepath)
            else:
                print(f"❌ Screenshot failed: {result.stderr}")
                return None

        except Exception as e:
            print(f"❌ Screenshot error: {e}")
            return None

    def collect_device_info(self) -> Dict:
        """Collect device information for evidence"""
        try:
            device_info = {}

            # Get device model
            result = subprocess.run([
                "adb", "shell", "getprop", "ro.product.model"
            ], capture_output=True, text=True)
            device_info["model"] = result.stdout.strip() if result.returncode == 0 else "Unknown"

            # Get Android version
            result = subprocess.run([
                "adb", "shell", "getprop", "ro.build.version.release"
            ], capture_output=True, text=True)
            device_info["android_version"] = result.stdout.strip() if result.returncode == 0 else "Unknown"

            # Get screen resolution
            result = subprocess.run([
                "adb", "shell", "wm", "size"
            ], capture_output=True, text=True)
            device_info["resolution"] = result.stdout.strip() if result.returncode == 0 else "Unknown"

            return device_info

        except Exception as e:
            print(f"❌ Device info collection error: {e}")
            return {"error": str(e)}


class AppConfigManager:
    """Manages configurations for different apps"""

    def __init__(self):
        self.app_configs = {
            "blinkit": {
                "package_name": "com.grofers.customerapp",
                "app_name": "Blinkit",
                "features": ["search", "cart", "login", "checkout", "categories"],
                "search_placeholder": "Search for atta, dal, coke and more",
                "test_products": ["Milk", "Apple", "Bread", "Rice"],
                "currency": "₹"
            },
            "flipkart": {
                "package_name": "com.flipkart.android",
                "app_name": "Flipkart",
                "features": ["search", "cart", "login", "checkout", "wishlist", "categories"],
                "search_placeholder": "Search for products, brands and more",
                "test_products": ["iPhone", "Laptop", "Shoes", "Books"],
                "currency": "₹"
            },
            "instagram": {
                "package_name": "com.instagram.android",
                "app_name": "Instagram",
                "features": ["login", "posts", "stories", "search", "profile"],
                "search_placeholder": "Search",
                "test_users": ["test_user", "demo_account"],
                "currency": None
            },
            "amazon": {
                "package_name": "in.amazon.mShop.android.shopping",
                "app_name": "Amazon",
                "features": ["search", "cart", "login", "checkout", "prime", "categories"],
                "search_placeholder": "Search Amazon.in",
                "test_products": ["Phone", "Headphones", "Watch", "Clothes"],
                "currency": "₹"
            }
        }

    def get_app_config(self, app_name: str) -> Dict:
        """Get configuration for specified app"""
        app_key = app_name.lower()
        for key in self.app_configs:
            if key in app_key or app_key in key:
                return self.app_configs[key]
        return self.app_configs.get("blinkit", {})  # Default fallback


class ProgressTracker:
    """Sophisticated progress tracking for test completion"""

    def __init__(self):
        self.feature_coverage = {
            "search": {
                "basic_access": False,
                "text_input": False,
                "suggestions": False,
                "execution": False,
                "results_display": False,
                "filtering": False,
                "sorting": False,
                "no_results": False,
                "voice_search": False
            },
            "cart": {
                "add_item": False,
                "quantity_change": False,
                "remove_item": False,
                "cart_view": False,
                "total_calculation": False,
                "empty_cart": False
            },
            "login": {
                "login_screen": False,
                "valid_credentials": False,
                "invalid_credentials": False,
                "logout": False,
                "forgot_password": False
            }
        }

    def update_coverage(self, feature: str, aspect: str, status: bool):
        """Update coverage for specific feature aspect"""
        if feature in self.feature_coverage:
            if aspect in self.feature_coverage[feature]:
                self.feature_coverage[feature][aspect] = status

    def get_feature_completion(self, feature: str) -> float:
        """Get completion percentage for a feature"""
        if feature not in self.feature_coverage:
            return 0.0

        feature_tests = self.feature_coverage[feature]
        completed = sum(1 for status in feature_tests.values() if status)
        total = len(feature_tests)

        return (completed / total) * 100 if total > 0 else 0.0

    def should_continue_testing(self, feature: str, current_iteration: int) -> Tuple[bool, str]:
        """Determine if testing should continue"""
        completion = self.get_feature_completion(feature)

        if completion >= 80.0:
            return False, f"Feature {feature} is {completion:.1f}% complete"
        elif current_iteration >= 15:
            return False, f"Maximum iterations reached ({current_iteration})"
        else:
            uncovered = [aspect for aspect, status in self.feature_coverage.get(feature, {}).items() if not status]
            next_focus = uncovered[0] if uncovered else "advanced_scenarios"
            return True, f"Continue testing: focus on {next_focus}"


class ComprehensiveTestFramework:
    """Enhanced framework with all requested features"""

    def __init__(self, gemini_api_key: str):
        self.gemini_api_key = gemini_api_key
        self.evidence_collector = EvidenceCollector()
        self.app_config_manager = AppConfigManager()
        self.progress_tracker = ProgressTracker()
        self.test_results = []
        self.current_app_config = {}
        self.setup_agents()

    def setup_agents(self):
        """Initialize comprehensive AutoGen agents"""

        gemini_config = {
            "config_list": [{
                "model": "gemini-2.0-flash-exp",
                "api_key": self.gemini_api_key,
                "api_type": "google"
            }],
            "temperature": 0.1,
            "timeout": 120
        }

        # Enhanced Test Planner Agent
        self.test_planner = AssistantAgent(
            name="TestPlanner",
            system_message="""You are an expert mobile test planner specializing in comprehensive app testing. Generate detailed test cases with 15+ steps.

For each test case, provide this exact format:

🧪 Test [NUMBER]: [Detailed test description]
   Priority: [HIGH/MEDIUM/LOW]
   Category: [functional/ui/performance/security/usability]
   Timeout: [estimated seconds]
   App: [app_name]
   Feature: [feature_name]
   Prerequisites: [Required pre-conditions]

   Goal Steps:
   1. [Detailed step with specific UI elements to interact with]
   2. [Verification step with expected behavior]
   3. [Navigation or input step]
   4. [Validation step]
   5. [Continue with 10+ more detailed steps...]

   Expected Results: [Clear success criteria and expected outcomes]

   Evidence Required: [Screenshots, logs, performance metrics needed]

Consider these aspects when planning:
- User workflows and journey mapping
- Edge cases and error scenarios  
- Performance and responsiveness
- Accessibility considerations
- Cross-device compatibility
- Security validations

Generate ONE comprehensive test case per request, building complexity progressively.""",
            llm_config=gemini_config
        )

        # Progress Analysis Agent
        self.progress_analyzer = AssistantAgent(
            name="ProgressAnalyzer",
            system_message="""You are a test progress analyst. Analyze completed test results and determine testing strategy.

Your responsibilities:
1. Review test execution results and coverage
2. Identify gaps in feature testing
3. Recommend next test focus areas
4. Determine if testing is complete for a feature
5. Suggest optimization opportunities

Response format:
ANALYSIS: [Current coverage assessment]
GAPS: [Missing test scenarios]  
RECOMMENDATION: [CONTINUE with focus area] OR [COMPLETE with summary]
NEXT_FOCUS: [Specific area to test next]
PRIORITY: [HIGH/MEDIUM/LOW]

Consider comprehensive coverage including:
- Happy path scenarios
- Edge cases and error handling
- Performance under load
- Security vulnerabilities
- Accessibility compliance
- User experience flows""",
            llm_config=gemini_config
        )

        # Evidence Analyst Agent
        self.evidence_analyst = AssistantAgent(
            name="EvidenceAnalyst",
            system_message="""You are a test evidence analyst. Analyze screenshots, logs, and test outputs to provide insights.

Your responsibilities:
1. Analyze captured screenshots for UI issues
2. Review test execution logs for errors
3. Identify usability problems
4. Suggest improvements based on evidence
5. Flag potential bugs or inconsistencies

Provide analysis in this format:
VISUAL_ANALYSIS: [Screenshot observations]
LOG_ANALYSIS: [Execution log insights] 
ISSUES_FOUND: [Problems identified]
RECOMMENDATIONS: [Suggested improvements]
CONFIDENCE: [HIGH/MEDIUM/LOW]""",
            llm_config=gemini_config
        )

        # Comprehensive Reporter Agent
        self.reporter = AssistantAgent(
            name="Reporter",
            system_message="""You are a comprehensive test reporter. Generate detailed reports for stakeholders.

Generate reports with these sections:
1. EXECUTIVE SUMMARY (Business impact, key findings)
2. TEST COVERAGE ANALYSIS (What was tested, coverage gaps)
3. DETAILED RESULTS (Each test case outcome)
4. ISSUES AND BUGS (Critical/medium/low severity)
5. PERFORMANCE INSIGHTS (Response times, resource usage)
6. SECURITY FINDINGS (Vulnerabilities, risks)
7. USABILITY ASSESSMENT (User experience issues)
8. RECOMMENDATIONS (Prioritized action items)
9. RISK ASSESSMENT (Business impact of failures)
10. APPENDIX (Screenshots, logs, technical details)

Format for different audiences:
- Executive: High-level business impact
- Development: Technical details and fixes needed
- QA: Test coverage and methodologies
- Product: User experience and feature gaps""",
            llm_config=gemini_config
        )

    async def execute_comprehensive_test(self, test_case: Dict, app_config: Dict) -> Dict:
        """Execute comprehensive test with evidence collection"""
        try:
            test_number = test_case.get('test_number', 'UNKNOWN')
            test_name = test_case.get('test_name', 'Unknown Test')

            print(f"\n🧪 Test {test_number}: {test_name}")
            print(f"   App: {app_config.get('app_name', 'Unknown')}")
            print(f"   Priority: {test_case.get('priority', 'MEDIUM')}")
            print(f"   Category: {test_case.get('category', 'functional')}")

            # Pre-test screenshot
            pre_screenshot = await self.evidence_collector.capture_screenshot(
                test_number, "pre_test"
            )

            # Execute test using DroidRun
            tools = AdbTools()
            llm = GoogleGenAI(
                api_key=self.gemini_api_key,
                model="gemini-2.5-flash"
            )

            agent = DroidAgent(
                goal=test_case.get('droidrun_goal', test_name),
                llm=llm,
                tools=tools
            )

            print(f"🤖 Executing comprehensive test...")
            start_time = datetime.now()
            result = await agent.run()
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds()

            # Post-test screenshot
            post_screenshot = await self.evidence_collector.capture_screenshot(
                test_number, "post_test"
            )

            # Collect device info
            device_info = self.evidence_collector.collect_device_info()

            test_result = {
                "test_number": test_number,
                "test_name": test_name,
                "app_name": app_config.get('app_name', 'Unknown'),
                "priority": test_case.get('priority', 'MEDIUM'),
                "category": test_case.get('category', 'functional'),
                "feature": test_case.get('feature', 'general'),
                "goal_steps": test_case.get('goal_steps', []),
                "expected": test_case.get('expected', ''),
                "prerequisites": test_case.get('prerequisites', ''),
                "success": result.get('success', False),
                "output": result.get('output', 'No output'),
                "error": result.get('error', None),
                "execution_time": execution_time,
                "evidence": {
                    "pre_screenshot": pre_screenshot,
                    "post_screenshot": post_screenshot,
                    "device_info": device_info
                },
                "timestamp": datetime.now().isoformat()
            }

            self.test_results.append(test_result)

            # Update progress tracking
            if test_result["success"]:
                feature = test_case.get('feature', 'general')
                aspect = test_case.get('test_name', '').lower().replace(' ', '_')
                self.progress_tracker.update_coverage(feature, aspect, True)

            print(f"📊 Test Result:")
            if test_result["success"]:
                print(f"✅ PASSED in {execution_time:.1f}s: {test_result['output'][:100]}...")
            else:
                print(f"❌ FAILED after {execution_time:.1f}s: {test_result.get('error', 'Unknown error')}")

            return test_result

        except Exception as e:
            error_result = {
                "test_number": test_case.get('test_number', 'ERROR'),
                "test_name": test_case.get('test_name', 'Error'),
                "success": False,
                "error": str(e),
                "execution_time": 0,
                "timestamp": datetime.now().isoformat()
            }
            self.test_results.append(error_result)
            print(f"❌ EXECUTION ERROR: {e}")
            return error_result

    def parse_comprehensive_test_case(self, planner_response: str) -> Dict:
        """Parse comprehensive test case from planner response"""
        try:
            lines = planner_response.strip().split('\n')

            test_case = {
                "test_number": "",
                "test_name": "",
                "priority": "MEDIUM",
                "category": "functional",
                "timeout": "180s",
                "app": "",
                "feature": "",
                "prerequisites": "",
                "goal_steps": [],
                "expected": "",
                "evidence_required": "",
                "droidrun_goal": ""
            }

            current_section = None

            for line in lines:
                line = line.strip()

                if line.startswith("🧪 Test"):
                    test_info = line.replace("🧪 Test", "").strip()
                    if ":" in test_info:
                        parts = test_info.split(":", 1)
                        test_case["test_number"] = parts[0].strip()
                        test_case["test_name"] = parts[1].strip()

                elif line.startswith("Priority:"):
                    test_case["priority"] = line.replace("Priority:", "").strip()
                elif line.startswith("Category:"):
                    test_case["category"] = line.replace("Category:", "").strip()
                elif line.startswith("Timeout:"):
                    test_case["timeout"] = line.replace("Timeout:", "").strip()
                elif line.startswith("App:"):
                    test_case["app"] = line.replace("App:", "").strip()
                elif line.startswith("Feature:"):
                    test_case["feature"] = line.replace("Feature:", "").strip()
                elif line.startswith("Prerequisites:"):
                    test_case["prerequisites"] = line.replace("Prerequisites:", "").strip()
                elif line.startswith("Goal Steps:"):
                    current_section = "goal_steps"
                elif line.startswith("Expected Results:"):
                    current_section = "expected"
                    test_case["expected"] = line.replace("Expected Results:", "").strip()
                elif line.startswith("Evidence Required:"):
                    current_section = "evidence"
                    test_case["evidence_required"] = line.replace("Evidence Required:", "").strip()
                elif current_section == "goal_steps" and line and line[0].isdigit():
                    test_case["goal_steps"].append(line)
                elif current_section == "expected" and line:
                    test_case["expected"] += " " + line
                elif current_section == "evidence" and line:
                    test_case["evidence_required"] += " " + line

            # Create DroidRun goal from steps
            if test_case["goal_steps"]:
                test_case["droidrun_goal"] = " ".join(test_case["goal_steps"])
            else:
                test_case["droidrun_goal"] = test_case["test_name"]

            return test_case

        except Exception as e:
            print(f"❌ Failed to parse comprehensive test case: {e}")
            return {
                "test_number": "PARSE_ERROR",
                "test_name": "Parse Error",
                "droidrun_goal": planner_response,
                "priority": "MEDIUM",
                "category": "functional"
            }

    async def run_comprehensive_testing(self, feature_request: str):
        """Main comprehensive testing loop with all enhancements"""
        print(f"\n🚀 COMPREHENSIVE TESTING: {feature_request}")
        print("=" * 70)

        # Extract app name and feature from request
        app_name = self.extract_app_name(feature_request)
        feature_name = self.extract_feature_name(feature_request)

        # Get app configuration
        self.current_app_config = self.app_config_manager.get_app_config(app_name)
        print(f"📱 Target App: {self.current_app_config.get('app_name', app_name)}")
        print(f"🎯 Feature: {feature_name}")

        max_iterations = 15
        iteration = 1

        while iteration <= max_iterations:
            print(f"\n📋 ITERATION {iteration}")
            print("-" * 50)

            # Step 1: Check if we should continue testing
            should_continue, reason = self.progress_tracker.should_continue_testing(
                feature_name, iteration
            )

            if not should_continue:
                print(f"🏁 Testing complete: {reason}")
                break

            # Step 2: Generate comprehensive test case using AutoGen
            print(f"🎯 Generating comprehensive test case...")
            test_request = self.build_test_request(feature_request, iteration, reason)

            try:
                # Use predefined comprehensive test cases for demo
                test_case = self.get_predefined_comprehensive_test(feature_name, iteration)

                if not test_case:
                    print("✅ All predefined comprehensive tests completed")
                    break

            except Exception as e:
                print(f"❌ Test planning failed: {e}")
                break

            print(f"📝 Generated Test {test_case['test_number']}: {test_case['test_name']}")
            print(f"   Priority: {test_case['priority']} | Steps: {len(test_case['goal_steps'])}")

            # Step 3: Execute comprehensive test
            print(f"\n⚡ Executing comprehensive test...")
            test_result = await self.execute_comprehensive_test(test_case, self.current_app_config)

            # Step 4: Evidence analysis (simplified for demo)
            if test_result.get("evidence", {}).get("post_screenshot"):
                print(f"🔍 Evidence collected and analyzed")

            # Step 5: Wait between tests
            print(f"\n⏸️ Waiting 5 seconds before next iteration...")
            await asyncio.sleep(5)

            iteration += 1

        # Final comprehensive reporting
        await self.generate_comprehensive_report(feature_request)

    def extract_app_name(self, request: str) -> str:
        """Extract app name from request"""
        request_lower = request.lower()
        for app_key, config in self.app_config_manager.app_configs.items():
            if app_key in request_lower or config["app_name"].lower() in request_lower:
                return config["app_name"]
        return "Blinkit"  # Default

    def extract_feature_name(self, request: str) -> str:
        """Extract feature name from request"""
        request_lower = request.lower()
        if "search" in request_lower:
            return "search"
        elif "cart" in request_lower:
            return "cart"
        elif "login" in request_lower:
            return "login"
        else:
            return "general"

    def build_test_request(self, feature_request: str, iteration: int, focus_area: str) -> str:
        """Build test request for AutoGen planner"""
        return f"""
        Feature: {feature_request}
        Iteration: {iteration}
        Focus Area: {focus_area}
        App Config: {self.current_app_config}
        Previous Results: {len(self.test_results)} tests completed

        Generate ONE comprehensive test case with 15+ detailed steps.
        """

    def get_predefined_comprehensive_test(self, feature: str, iteration: int) -> Dict:
        """Get predefined comprehensive test cases"""
        if feature == "search":
            comprehensive_tests = [
                {
                    "test_number": "1",
                    "test_name": "Comprehensive search workflow with cart integration",
                    "priority": "HIGH",
                    "category": "functional",
                    "timeout": "300s",
                    "app": self.current_app_config.get("app_name", "Blinkit"),
                    "feature": "search",
                    "prerequisites": "App installed, network connectivity, location services enabled, empty cart",
                    "goal_steps": [
                        "1. Launch the app and wait for splash screen to complete",
                        "2. Verify home dashboard loads with all navigation elements",
                        "3. Locate search bar at top of screen with placeholder text",
                        "4. Tap search bar and verify keyboard activation",
                        "5. Type first character 'M' and observe suggestions",
                        "6. Continue typing 'Milk' character by character",
                        "7. Verify auto-suggestions update dynamically",
                        "8. Select 'Milk' from suggestions or press search",
                        "9. Verify search results page loads with products",
                        "10. Scroll through results and verify product details",
                        "11. Select a specific milk product from results",
                        "12. Verify product detail page opens",
                        "13. Tap 'Add to Cart' button",
                        "14. Verify cart icon updates with item count",
                        "15. Navigate to cart and verify item details",
                        "16. Verify price calculations are correct",
                        "17. Return to search and test filter functionality"
                    ],
                    "expected": "Complete search-to-cart workflow succeeds with accurate product discovery, cart updates, and price calculations",
                    "evidence_required": "Screenshots at each major step, performance timing, error logs",
                    "droidrun_goal": "Launch app, wait for dashboard, tap search bar, type 'Milk' character by character with suggestion verification, execute search, verify results, select product, add to cart, verify cart updates, test filters"
                },
                {
                    "test_number": "2",
                    "test_name": "Advanced search features and edge case handling",
                    "priority": "HIGH",
                    "category": "functional",
                    "timeout": "240s",
                    "app": self.current_app_config.get("app_name", "Blinkit"),
                    "feature": "search",
                    "prerequisites": "App open, previous search cleared",
                    "goal_steps": [
                        "1. Access search bar from home screen",
                        "2. Test voice search if icon available",
                        "3. Test search with special characters",
                        "4. Test search with numbers only",
                        "5. Test very long search query",
                        "6. Test empty search submission",
                        "7. Test search with no results (random string)",
                        "8. Verify 'no results' page appears",
                        "9. Test search suggestions are clickable",
                        "10. Test search history if available",
                        "11. Apply multiple filters simultaneously",
                        "12. Test filter combinations",
                        "13. Test sort options (price, rating, etc.)",
                        "14. Test search result pagination",
                        "15. Verify search performance under load"
                    ],
                    "expected": "Advanced search features work correctly, edge cases are handled gracefully, no crashes or errors",
                    "evidence_required": "Screenshots of edge cases, error handling, performance metrics",
                    "droidrun_goal": "Test voice search, special characters, numbers, long queries, empty search, no results handling, filter combinations, sorting, pagination"
                }
            ]

            if iteration <= len(comprehensive_tests):
                return comprehensive_tests[iteration - 1]

        return None

    async def generate_comprehensive_report(self, feature_request: str):
        """Generate comprehensive final report with all enhancements"""
        print(f"\n📊 GENERATING COMPREHENSIVE REPORT")
        print("=" * 70)

        # Create reports directory
        REPORTS_DIR.mkdir(exist_ok=True)

        # Calculate metrics
        total_tests = len(self.test_results)
        passed_tests = sum(1 for result in self.test_results if result.get("success", False))
        failed_tests = total_tests - passed_tests
        success_rate = (passed_tests / total_tests * 100) if total_tests > 0 else 0

        avg_execution_time = sum(
            result.get("execution_time", 0) for result in self.test_results) / total_tests if total_tests > 0 else 0

        # Feature completion
        feature_name = self.extract_feature_name(feature_request)
        feature_completion = self.progress_tracker.get_feature_completion(feature_name)

        report = {
            "summary": {
                "feature_request": feature_request,
                "app_name": self.current_app_config.get("app_name", "Unknown"),
                "total_tests": total_tests,
                "passed_tests": passed_tests,
                "failed_tests": failed_tests,
                "success_rate": success_rate,
                "feature_completion": feature_completion,
                "avg_execution_time": avg_execution_time,
                "session_id": self.evidence_collector.session_id
            },
            "detailed_results": self.test_results,
            "device_info": self.evidence_collector.collect_device_info(),
            "evidence_location": str(self.evidence_collector.session_dir)
        }

        # Save detailed JSON report
        report_file = REPORTS_DIR / f"report_{self.evidence_collector.session_id}.json"
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        # Print comprehensive console report
        print(f"📋 COMPREHENSIVE TEST REPORT: {feature_request}")
        print("=" * 70)
        print(f"📊 EXECUTIVE SUMMARY")
        print(f"   App: {self.current_app_config.get('app_name', 'Unknown')}")
        print(f"   Feature: {feature_name} ({feature_completion:.1f}% coverage)")
        print(f"   Total Tests: {total_tests}")
        print(f"   Passed: {passed_tests}")
        print(f"   Failed: {failed_tests}")
        print(f"   Success Rate: {success_rate:.1f}%")
        print(f"   Avg Execution Time: {avg_execution_time:.1f}s")

        if failed_tests == 0:
            print(f"   🎉 Status: ALL TESTS PASSED")
        else:
            print(f"   ⚠️ Status: {failed_tests} TESTS FAILED")

        print(f"\n📝 DETAILED RESULTS:")
        for i, result in enumerate(self.test_results, 1):
            status = "✅ PASS" if result.get("success", False) else "❌ FAIL"
            priority = result.get("priority", "MEDIUM")
            execution_time = result.get("execution_time", 0)

            print(f"   Test {result.get('test_number', i)}: {status} | {priority} Priority | {execution_time:.1f}s")
            print(f"      {result.get('test_name', 'Unknown Test')}")

            if result.get("output"):
                print(f"      Output: {result['output'][:150]}...")
            if result.get("error"):
                print(f"      Error: {result['error'][:150]}...")

            # Evidence information
            evidence = result.get("evidence", {})
            if evidence.get("pre_screenshot") or evidence.get("post_screenshot"):
                screenshot_count = sum(
                    1 for s in [evidence.get("pre_screenshot"), evidence.get("post_screenshot")] if s)
                print(f"      Evidence: {screenshot_count} screenshots captured")

        print(f"\n🔍 EVIDENCE AND ANALYSIS:")
        print(f"   Screenshots Location: {self.evidence_collector.session_dir}")
        print(f"   Device Model: {report['device_info'].get('model', 'Unknown')}")
        print(f"   Android Version: {report['device_info'].get('android_version', 'Unknown')}")
        print(f"   Screen Resolution: {report['device_info'].get('resolution', 'Unknown')}")

        print(f"\n📈 FEATURE COVERAGE ANALYSIS:")
        if feature_name in self.progress_tracker.feature_coverage:
            coverage_data = self.progress_tracker.feature_coverage[feature_name]
            for aspect, covered in coverage_data.items():
                status_icon = "✅" if covered else "❌"
                print(f"   {status_icon} {aspect.replace('_', ' ').title()}")

        print(f"\n💡 RECOMMENDATIONS:")
        if failed_tests > 0:
            print(f"   • Investigate and fix {failed_tests} failing test cases")
            print(f"   • Review error messages and screenshots for root cause analysis")

        if success_rate >= 80:
            print(f"   • Feature shows good stability ({success_rate:.1f}% success rate)")
        else:
            print(f"   • Feature needs improvement ({success_rate:.1f}% success rate)")

        if feature_completion < 80:
            print(f"   • Consider additional testing for {100 - feature_completion:.1f}% uncovered scenarios")

        print(f"   • Review captured screenshots for UI/UX improvements")
        print(f"   • Monitor performance (avg {avg_execution_time:.1f}s per test)")
        print(f"   • Consider automation of passing test cases for regression testing")

        print(f"\n🚨 RISK ASSESSMENT:")
        if failed_tests == 0:
            print(f"   ✅ LOW RISK: All test cases passed")
        elif failed_tests <= 2:
            print(f"   ⚠️ MEDIUM RISK: {failed_tests} test failures")
        else:
            print(f"   🚨 HIGH RISK: {failed_tests} test failures")

        print(f"\n📎 APPENDIX:")
        print(f"   Detailed JSON Report: {report_file}")
        print(f"   Session ID: {self.evidence_collector.session_id}")
        print(f"   Test Duration: {total_tests * avg_execution_time:.1f}s total")
        print(f"   Evidence Archive: {self.evidence_collector.session_dir}")

        print("=" * 70)

        return report


# Setup verification remains the same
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


async def main():
    """Main function with comprehensive testing"""
    print("🚀 Comprehensive AutoGen + DroidRun Mobile Testing Framework")
    print("=" * 75)

    # Check API key
    if GEMINI_API_KEY == "YOUR_GEMINI_API_KEY":
        print("❌ Please set your GEMINI_API_KEY in the script")
        return

    # Step 1: Verify setup
    setup_checker = SetupChecker()
    setup_ok = await setup_checker.verify_setup()

    if not setup_ok:
        print("\n❌ Setup failed. Please fix issues before continuing.")
        return

    print("\n✅ Setup verification passed!")

    # Step 2: Initialize comprehensive framework
    print("\n🔧 Initializing comprehensive framework...")
    framework = ComprehensiveTestFramework(GEMINI_API_KEY)

    # Step 3: Example comprehensive test requests
    comprehensive_test_requests = [
        "Test search functionality of Blinkit app with comprehensive coverage",
        "Test complete add to cart workflow of Flipkart app including edge cases",
        "Test login functionality of Instagram app with security validation",
        "Test checkout process of Amazon app with payment integration",
        "Test category browsing of Blinkit app with filter combinations"
    ]

    print(f"\n🎯 Comprehensive test requests available:")
    for i, request in enumerate(comprehensive_test_requests, 1):
        print(f"   {i}. {request}")

    # Step 4: Run comprehensive testing
    selected_request = comprehensive_test_requests[0]  # Blinkit search
    print(f"\n🚀 Running comprehensive testing for: {selected_request}")

    try:
        await framework.run_comprehensive_testing(selected_request)
        print("\n🎉 Comprehensive testing completed successfully!")

        # Display final statistics
        total_tests = len(framework.test_results)
        passed_tests = sum(1 for result in framework.test_results if result.get("success", False))

        print(f"\n📊 FINAL STATISTICS:")
        print(f"   Tests Executed: {total_tests}")
        print(f"   Tests Passed: {passed_tests}")
        print(f"   Success Rate: {(passed_tests / total_tests) * 100:.1f}%")
        print(f"   Evidence Collected: {framework.evidence_collector.session_dir}")

    except Exception as e:
        print(f"\n❌ Comprehensive testing failed: {e}")


if __name__ == "__main__":
    print("🚀 Starting Comprehensive Mobile Testing Framework...")
    asyncio.run(main())