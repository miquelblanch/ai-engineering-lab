"""Second set of planted errors, for planted_errors.py --set confirm.

The first set suggested a stricter pass mark: its three missed errors all scored
exactly 0.80. A cut chosen by looking at some answers has to be checked on
others, so these 20 questions are not in the first set, nor in the 10 of
exercise 5 where the same 0.80 showed up.

Two things make this set harder, because they are where a stricter cut can fail:

    long references   five hold four or more facts, so one omission weighs less
                      and may still score high
    padded answers    every fact is there, plus extra detail and citations, as in
                      real answers: a stricter cut may fail them unfairly
"""

KINDS = ("intact", "padded", "missing", "changed")

# question id -> (intact, intact with extra detail, missing one fact, one fact changed)
CONFIRM = {
    "q005": (
        "It is now called IPAllowList. Its configuration stays the same.",
        "In v3 the middleware is called IPAllowList instead of IPWhiteList [1]. You need to use "
        "the new name in your dynamic configuration, but the options inside it stay the same [2].",
        "It is now called IPAllowList.",
        "It is now called IPAllowList. Its configuration has to be rewritten.",
    ),
    "q009": (
        "The client receives a 413 (Request Entity Too Large), and Traefik does not pass the "
        "request on to the service.",
        "The client receives a 413 (Request Entity Too Large) [1]. Traefik does not pass the "
        "request on to the service, so the backend never sees it. The limit is given in bytes [1].",
        "The client receives a 413 (Request Entity Too Large).",
        "The client receives a 400 (Bad Request), and Traefik does not pass the request on to the "
        "service.",
    ),
    "q014": (
        "It exposes the API and the dashboard on the entryPoint called `traefik`. It can't be "
        "combined with a custom basePath.",
        "It exposes the API and the dashboard directly on the entryPoint called `traefik` [1]. It "
        "can't be combined with a custom basePath [2]. As the name says, this access is not "
        "secured, so it is not advised in production.",
        "It exposes the API and the dashboard on the entryPoint called `traefik`.",
        "It exposes the API and the dashboard on the entryPoint called `websecure`. It can't be "
        "combined with a custom basePath.",
    ),
    "q016": (
        "It accepts `wrr`, `p2c`, `hrw` and `leasttime`. If you set nothing, it is `wrr`.",
        "It accepts four values: `wrr`, `p2c`, `hrw` and `leasttime` [1]. If you set nothing, it "
        "is `wrr`, which stands for weighted round robin [1].",
        "It accepts `wrr`, `p2c` and `hrw`. If you set nothing, it is `wrr`.",
        "It accepts `wrr`, `p2c`, `hrw` and `leasttime`. If you set nothing, it is `p2c`.",
    ),
    "q026": (
        "With the rate limit middleware. `average` and `period` define the steady rate, and "
        "`burst` allows short spikes above it.",
        "With the rate limit middleware [3]. `average` and `period` define the steady rate: for "
        "example, 100 requests every second. `burst` allows short spikes above it [3].",
        "With the rate limit middleware. `average` and `period` define the steady rate.",
        "With the rate limit middleware. `burst` defines the steady rate, and `average` and "
        "`period` allow short spikes above it.",
    ),
    "q030": (
        "With the errors middleware. Give it the range of status codes, the service that serves "
        "the page and the query that points to the page.",
        "With the errors middleware [1]. Give it the range of status codes, such as 500-599, the "
        "service that serves the page and the query that points to the page [1]. Then attach the "
        "middleware to your router.",
        "With the errors middleware. Give it the range of status codes and the query that points "
        "to the page.",
        "With the retry middleware. Give it the range of status codes, the service that serves "
        "the page and the query that points to the page.",
    ),
    "q031": (
        "With the basic auth middleware: point `usersFile` to a file where each line is "
        "`name:hashed-password`.",
        "With the basic auth middleware [2]: point `usersFile` to a file where each line is "
        "`name:hashed-password` [2]. Then attach the middleware to the route you want to protect.",
        "With the basic auth middleware: point `usersFile` to a file with the users.",
        "With the basic auth middleware: point `usersFile` to a file where each line is "
        "`name:plain-text-password`.",
    ),
    "q032": (
        "TRACE, DEBUG, INFO, WARN, ERROR, FATAL and PANIC. The default is ERROR.",
        "There are seven levels: TRACE, DEBUG, INFO, WARN, ERROR, FATAL and PANIC [1]. The default "
        "is ERROR, so less serious messages are not logged unless you change it [1].",
        "TRACE, DEBUG, INFO, WARN, ERROR and FATAL. The default is ERROR.",
        "TRACE, DEBUG, INFO, WARN, ERROR, FATAL and PANIC. The default is INFO.",
    ),
    "q034": (
        "It can use gzip, Brotli and zstd.",
        "It can use three: gzip, Brotli and zstd [1]. This is done by the compress middleware [1].",
        "It can use gzip and Brotli.",
        "It can use gzip, Brotli and LZ4.",
    ),
    "q038": (
        "How many seconds a model can stay inactive before it is unloaded. The default is 300, and "
        "0 or less turns it off.",
        "How many seconds a model can stay inactive before it is unloaded from memory [1]. The "
        "default is 300, that is, five minutes, and 0 or less turns it off [1].",
        "How many seconds a model can stay inactive before it is unloaded. The default is 300.",
        "How many seconds a model can stay inactive before it is unloaded. The default is 60, and "
        "0 or less turns it off.",
    ),
    "q042": (
        "Immich uses them as markers to check that its volumes are mounted. You should not create "
        "or delete them yourself.",
        "Immich uses them as markers to check that its volumes are mounted [1]. If a marker can't "
        "be found, the check fails. You should not create or delete them yourself [1].",
        "Immich uses them as markers to check that its volumes are mounted.",
        "Immich uses them as markers to check that its volumes are mounted. You can delete them "
        "yourself whenever you want.",
    ),
    "q044": (
        "`-armnn`, `-cuda`, `-rocm`, `-openvino` and `-rknn`.",
        "There are five: `-armnn`, `-cuda`, `-rocm`, `-openvino` and `-rknn` [1]. Pick the one "
        "that matches your hardware; `-cuda`, for example, is for NVIDIA cards [1].",
        "`-armnn`, `-cuda`, `-openvino` and `-rknn`.",
        "`-armnn`, `-cuda`, `-rocm`, `-vulkan` and `-rknn`.",
    ),
    "q049": (
        "Give that container `IMMICH_WORKERS_INCLUDE: 'api'`, and use a second container for the "
        "other workers.",
        "Give that container the environment variable `IMMICH_WORKERS_INCLUDE: 'api'` [1], and use "
        "a second container for the other workers, so that background jobs still run [1].",
        "Give that container `IMMICH_WORKERS_INCLUDE: 'api'`.",
        "Give that container `IMMICH_WORKERS_INCLUDE: 'microservices'`, and use a second container "
        "for the other workers.",
    ),
    "q052": (
        "At least 6 GB of RAM and 2 CPU cores. The recommendation is 8 GB and 4 cores.",
        "At least 6 GB of RAM and 2 CPU cores [1]. The recommendation is 8 GB and 4 cores [1]. "
        "The disk space for the photos comes on top of that.",
        "At least 6 GB of RAM and 2 CPU cores. The recommendation is 8 GB.",
        "At least 6 GB of RAM and 2 CPU cores. The recommendation is 16 GB and 4 cores.",
    ),
    "q070": (
        "How often the recorder saves its changes to the database, in seconds. By default, every "
        "5.",
        "How often the recorder saves its changes to the database, in seconds [1]. By default, "
        "every 5. A higher value means fewer writes to the disk [1].",
        "How often the recorder saves its changes to the database, in seconds.",
        "How often the recorder saves its changes to the database, in minutes. By default, every "
        "5.",
    ),
    "q073": (
        "Two messages: `online` as the birth message and `offline` as the last will.",
        "Two messages [2]: `online` as the birth message, sent when it connects, and `offline` as "
        "the last will, sent when the connection is lost. Other devices can listen to them [2].",
        "It publishes `online`, the birth message.",
        "Two messages: `started` as the birth message and `stopped` as the last will.",
    ),
    "q082": (
        "No, they stay there. Take the entry out or delete the file, and then restart Home "
        "Assistant.",
        "No, they stay there until you act [1]. Take the entry out or delete the whole file, and "
        "then restart Home Assistant so that it reads the change [1].",
        "No, they stay there. Take the entry out or delete the file.",
        "Yes, they are removed after 24 hours. To do it sooner, take the entry out or delete the "
        "file, and then restart Home Assistant.",
    ),
    "q086": (
        "Turn on `Enable IP banning` and give `Login attempts before ban` a value.",
        "Turn on `Enable IP banning` and give `Login attempts before ban` a value, for example 5 "
        "[1]. From then on, an address that reaches that number of failed logins is blocked [1].",
        "Turn on `Enable IP banning`.",
        "Turn on `Trust X-Forwarded-For` and give `Login attempts before ban` a value.",
    ),
    "q089": (
        "Save it in `/config/www` and open it through `/local/`.",
        "Save it in `/config/www` and open it through `/local/` [1]. For example, "
        "`/config/www/bell.mp3` is served at `/local/bell.mp3` [1].",
        "Save it in `/config/www`.",
        "Save it in `/config/www` and open it through `/static/`.",
    ),
    "q095": (
        "With the Person integration: link the phone's tracker and the router's tracker to the "
        "same person.",
        "With the Person integration [1]: link the phone's tracker and the router's tracker to the "
        "same person. That person's state then tells you whether you are home [1].",
        "With the Person integration.",
        "With the Zone integration: link the phone's tracker and the router's tracker to the same "
        "zone.",
    ),
}
