from ai_support_assistant.ticket_processor import process_ticket


def main():
    message = input("Enter customer message: ")

    result = process_ticket(message)

    print(result)


if __name__ == "__main__":
    main()
