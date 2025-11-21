import os
import sys

# https://github.com/TeraMind244/mp4-to-avi-converter

def convert_mp4_to_avi(input_file_name):
    output = input_file_name.replace('.mp4', '.avi', 1)
    cmd = 'ffmpeg -i "{input}" -c:v libx264 -c:a libmp3lame -b:a 384K "{output}"'.format(
                                                    input = input_file_name, 
                                                    output = output)
    # print(cmd)
    return os.popen(cmd)

def main():
    input_file_name = sys.argv[1]
    try:
        convert_mp4_to_avi(input_file_name)
    except:
        raise

if __name__ == "__main__":
   main()
