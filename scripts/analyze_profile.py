import pstats
import sys

def main():
    if len(sys.argv) != 2:
        print("usage: python analyze_profile.py <profile_file.prof>")
        sys.exit(1)

    profile_path = sys.argv[1]
    stats = pstats.Stats(profile_path)

    print("top 20 functions by cumulative time")
    stats.sort_stats("cumulative").print_stats(20)

    print("top 20 functions by total time, excludes sub-calls")
    stats.sort_stats("tottime").print_stats(20)

    print("top 20 functions by number of calls")
    stats.sort_stats("ncalls").print_stats(20)

if __name__ == "__main__":
    main()