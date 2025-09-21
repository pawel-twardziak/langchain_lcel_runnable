#!/usr/bin/env python3
"""
Interactive CLI for learning LangChain LCEL concepts.
Provides guided learning experience with mode suggestions.
"""

import subprocess
import sys
from pathlib import Path
from typing import Optional
import questionary


class LCELLearningCLI:
    """Interactive CLI for guided LCEL learning experience."""

    # Learning progression order - matches the choices in runnable.py
    MODES = [
        # Foundation (Essential LCEL)
        "basic",
        "sequence",
        "lambda",
        "passthrough",
        # Data Operations
        "parallel",
        "assign",
        "pick",
        "each",
        # Control Flow
        "branch",
        "retry",
        "fallbacks",
        # Advanced Features
        "history",
        "configurable",
        "langgraph",
    ]

    # Mode descriptions for better user experience
    MODE_DESCRIPTIONS = {
        "basic": "Core LCEL: prompt → model → parser (invoke, batch, stream)",
        "sequence": "Step composition with RunnableSequence and .pipe()",
        "lambda": "Custom functions with RunnableLambda",
        "passthrough": "Identity operations with RunnablePassthrough.assign()",
        "parallel": "Concurrent execution with RunnableParallel and dict syntax",
        "assign": "Adding computed fields with .assign()",
        "pick": "Selecting specific fields with .pick()",
        "each": "List processing with RunnableEach and .map()",
        "branch": "Conditional execution with RunnableBranch",
        "retry": "Error recovery with .with_retry()",
        "fallbacks": "Alternative execution paths with .with_fallbacks()",
        "history": "Stateful conversations with RunnableWithMessageHistory",
        "configurable": "Runtime parameters with .configurable_fields()",
        "langgraph": "Complex graph-based workflows with LangGraph",
    }

    # Learning sections for organized display
    SECTIONS = {
        "Foundation (Essential LCEL)": ["basic", "sequence", "lambda", "passthrough"],
        "Data Operations": ["parallel", "assign", "pick", "each"],
        "Control Flow": ["branch", "retry", "fallbacks"],
        "Advanced Features": ["history", "configurable", "langgraph"],
    }

    def __init__(self):
        self.runnable_script = Path(__file__).parent / "runnable.py"
        self.last_mode: Optional[str] = None
        self.completed_modes = set()

    def get_next_suggested_mode(self, current_mode: str) -> Optional[str]:
        """Get the next logical mode in the learning progression."""
        try:
            current_index = self.MODES.index(current_mode)
            if current_index < len(self.MODES) - 1:
                return self.MODES[current_index + 1]
        except ValueError:
            pass
        return None

    def display_welcome(self):
        """Display welcome message and learning path overview."""
        print("=" * 80)
        print("🚀 LangChain LCEL Interactive Learning Experience")
        print("=" * 80)
        print()
        print("This interactive CLI guides you through LangChain Expression Language (LCEL)")
        print("concepts in the optimal learning order. Each mode demonstrates different")
        print("LCEL patterns with both explicit classes and convenience methods.")
        print()

        # Display learning path
        print("📚 Learning Path:")
        print("-" * 50)
        for section, modes in self.SECTIONS.items():
            print(f"\n{section}:")
            for mode in modes:
                status = "✓" if mode in self.completed_modes else "○"
                print(f"  {status} {mode:12} - {self.MODE_DESCRIPTIONS[mode]}")
        print()

    def display_mode_menu(self, suggested_mode: Optional[str] = None):
        """Display mode selection menu with suggestions."""
        print("-" * 80)
        print("🎯 Mode Selection")
        print("-" * 80)

        if suggested_mode:
            print(f"💡 Suggested next mode: '{suggested_mode}'")
            print(f"   {self.MODE_DESCRIPTIONS[suggested_mode]}")
            print()

        print("Available modes:")
        for section, modes in self.SECTIONS.items():
            print(f"\n{section}:")
            for i, mode in enumerate(modes, 1):
                status = "✓" if mode in self.completed_modes else "○"
                suggestion = " (suggested)" if mode == suggested_mode else ""
                print(f"  {status} {mode}{suggestion}")

        print(f"\nOther commands:")
        print("  help    - Show detailed mode descriptions")
        print("  status  - Show learning progress")
        print("  quit    - Exit the CLI")
        print()

    def display_help(self):
        """Display detailed help information."""
        print("-" * 80)
        print("📖 Detailed Mode Descriptions")
        print("-" * 80)

        for section, modes in self.SECTIONS.items():
            print(f"\n{section}:")
            print("=" * len(section))
            for mode in modes:
                status = "✓" if mode in self.completed_modes else "○"
                print(f"\n{status} {mode}")
                print(f"   {self.MODE_DESCRIPTIONS[mode]}")
        print()

    def display_status(self):
        """Display current learning progress."""
        completed = len(self.completed_modes)
        total = len(self.MODES)
        percentage = (completed / total) * 100

        print("-" * 80)
        print("📊 Learning Progress")
        print("-" * 80)
        print(f"Progress: {completed}/{total} modes completed ({percentage:.1f}%)")
        print()

        if self.completed_modes:
            print("✅ Completed modes:")
            for mode in self.MODES:
                if mode in self.completed_modes:
                    print(f"   ✓ {mode} - {self.MODE_DESCRIPTIONS[mode]}")

        remaining = [mode for mode in self.MODES if mode not in self.completed_modes]
        if remaining:
            print(f"\n📝 Remaining modes ({len(remaining)}):")
            for mode in remaining:
                print(f"   ○ {mode} - {self.MODE_DESCRIPTIONS[mode]}")
        print()

    def run_mode(self, mode: str) -> bool:
        """Run the specified mode and return success status."""
        if not self.runnable_script.exists():
            print(f"❌ Error: {self.runnable_script} not found!")
            return False

        print(f"🏃 Running mode: {mode}")
        print(f"📋 {self.MODE_DESCRIPTIONS[mode]}")
        print("=" * 80)

        try:
            # Run the runnable.py script with the specified mode
            result = subprocess.run(
                [sys.executable, str(self.runnable_script), "--mode", mode],
                cwd=self.runnable_script.parent,
                check=False,
                text=True
            )

            print("=" * 80)
            if result.returncode == 0:
                print(f"✅ Mode '{mode}' completed successfully!")
                self.completed_modes.add(mode)
                self.last_mode = mode
                return True
            else:
                print(f"❌ Mode '{mode}' failed with exit code {result.returncode}")
                return False

        except Exception as e:
            print(f"❌ Error running mode '{mode}': {e}")
            return False

    def get_user_input(self, suggested_mode: Optional[str] = None) -> str:
        """Get user selection using a dropdown, with suggested preselected.

        Includes special commands at the bottom.
        """
        choices = self.MODES + ["help", "status", "quit"]
        default_choice = suggested_mode if suggested_mode in self.MODES else self.MODES[0]

        try:
            selection = questionary.select(
                "Select a mode (or command)",
                choices=choices,
                default=default_choice,
            ).ask()
        except Exception:
            # Fallback to text input
            if suggested_mode:
                prompt = f"Select mode (or press Enter for '{suggested_mode}'): "
            else:
                prompt = "Select mode: "
            user_input = input(prompt).strip()
            if not user_input and suggested_mode:
                return suggested_mode
            return user_input

        return selection or ""

    def run(self):
        """Main CLI loop."""
        self.display_welcome()

        try:
            while True:
                # Determine suggested mode
                suggested_mode = None
                if self.last_mode:
                    suggested_mode = self.get_next_suggested_mode(self.last_mode)
                elif not self.completed_modes:
                    suggested_mode = self.MODES[0]  # Start with basic

                self.display_mode_menu(suggested_mode)
                user_input = self.get_user_input(suggested_mode)

                # Handle special commands
                if user_input in ['quit', 'q', 'exit']:
                    break
                elif user_input in ['help', 'h']:
                    self.display_help()
                    continue
                elif user_input in ['status', 's']:
                    self.display_status()
                    continue
                elif user_input == '':
                    print("Please enter a mode or command.")
                    continue

                # Validate mode selection
                if user_input not in self.MODES:
                    print(f"❌ Invalid mode: '{user_input}'")
                    print(f"Valid modes: {', '.join(self.MODES)}")
                    continue

                # Run the selected mode
                print()
                success = self.run_mode(user_input)

                if success:
                    print()
                    input("Press Enter to continue...")
                else:
                    print()
                    retry = input("Would you like to retry this mode? (y/N): ").strip().lower()
                    if retry in ['y', 'yes']:
                        continue

                print()

        except KeyboardInterrupt:
            print("\n\n👋 Goodbye! Happy learning!")
        except Exception as e:
            print(f"\n❌ Unexpected error: {e}")
            sys.exit(1)

        # Final progress summary
        print("\n" + "=" * 80)
        print("🎓 Learning Session Complete!")
        print("=" * 80)
        self.display_status()

        if len(self.completed_modes) == len(self.MODES):
            print("🎉 Congratulations! You've completed all LCEL learning modes!")
            print("You now have a comprehensive understanding of LangChain Expression Language.")
        else:
            print("💪 Great progress! Feel free to return anytime to continue learning.")

        print("\n👋 Happy coding with LangChain!")


def main():
    """Main entry point."""
    cli = LCELLearningCLI()
    cli.run()


if __name__ == "__main__":
    main()