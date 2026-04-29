from .app import main


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt as e:
        print(e)
