04_chatbot.md

# Model card: HR assistant (intent-tfidf-lr-1.0 plus dialogue logic)
Where it runs: live API, POST /v1/chat, with a mock HR system running inside the service.
Purpose: answer HR policy questions and a user's own leave and payslip questions, with memory for follow-ups.
Data: chatbot_nlu_training (858 messages, 33 intents, 26 each), chatbot_test_set (132 unseen messages), hr_faq (30 answers), 12 sample dialogues.
Method: TF-IDF (words and character pieces) with logistic regression; confidence limit 0.5 chosen from cross-validation on the training data, not the test set; FAQ answers by text similarity; slot extraction (month); session memory; the user and role come from the verified X-Demo-User header, never from the message.
Metrics: test accuracy 0.826 (cross-validation said 0.992, which is too optimistic because the training messages share templates). At the 0.5 limit the bot answers 58% of test messages with 94.8% accuracy and says "I am not sure" on the rest. 27 of 28 dialogue turns passed at first; a greeting rule fixed "hi" (added after seeing it fail). 34 tests pass.
Fairness and safety: questions about another person's pay are refused for every role (tested for employee, HR and admin); a role typed in the message or body is ignored; chit-chat never calls the HR system.
Limits: templated training data, so slang and paraphrases get low confidence; a few wrong answers are confident ("my team name" 0.86); attrition, payroll-flag, salary-band and headcount intents return the right intent but a "not connected yet" reply; sessions live in memory and are lost on a restart.