"""Digests of bootstrap files that Kohaku (formerly nanobot) has shipped as defaults.

Workspaces created by older versions keep those default files on disk. A file whose
stripped content matches one of these digests was never customized, so prompt assembly
may skip it or replace it with the current bundled default.

Entries cover every committed version of the workspace templates and the inline
onboarding templates. Never remove an entry. When a bundled template changes, add the
new digest here; ``tests/agent/test_bootstrap_defaults.py`` enforces this.
"""

from __future__ import annotations

KNOWN_DEFAULT_DIGESTS: dict[str, frozenset[str]] = {
    "AGENTS.md": frozenset({
        "85fb24e2a4c8462608eb6263bda6e06be605bf476de5872e2c5fd404b4e662b1",  # d4cc48afd workspace/AGENTS.md
        "8d22ba1d407dcf3010e8e7d0594d0a351ac8473ab0391cca447e545d591ebbcc",  # 30d6e4b4b workspace/AGENTS.md
        "85ce2a9ce6daa12fb8bf6d012f2bfcfa891e86eaae6f69bb351d98a9b764b3d0",  # bf1dc7c0d workspace/AGENTS.md
        "863150ae030a741c14bf73628df495d632454c17a1d8c3d876945e4767719b82",  # 94c21fc23 workspace/AGENTS.md
        "d27add96ec91dfb39807480504d93f865ee19866e67a0d11b8d8241920b75a8f",  # 1ae47058d nanobot/cli/commands.py inline
        "277d2bb295247b210b5af198d58a137f6aa1bc774690f7dad80ef0b7f6835ec7",  # 35e3f7ed2 nanobot/templates/AGENTS.md
        "c1881a6e10b086dc875e022a6bf237985e89a76a5ab09548af800ed7e663c730",  # 577b3d104 nanobot/templates/AGENTS.md
        "7a6edca85cac51a3a53fb6d8be16b143176169d00bbcccf12fcd1f9e2a2dff0a",  # e4376896e nanobot/cli/commands.py inline
        "fcbccac743655289514e9c4ceb0f61482a108030f08c3affd6f2b7be68ae6e9b",  # cdbede2fa nanobot/templates/AGENTS.md
        "15d53dd70ccb682673b87ef7d7c526d54db61e7a6b877253088370a7a0058cd4",  # c05cb2ef6 nanobot/templates/AGENTS.md
        "ef9a32c25961bc7af900cd39565c1fb3b7c1ff153f69c738f5ca81f9815d6ee4",  # edb821e10 nanobot/templates/AGENTS.md
        "0e6c5455863eab4e63686a2665be9af597f23f0f97be4c74e02409966f8617b7",  # 1c5379035 nanobot/templates/AGENTS.md
        "e657ecae2af50cf0846a9f7e57c476cffbcb272d37864fdc43983b02c6a08687",  # d29fcaf5d nanobot/templates/AGENTS.md
        "25219951efc876b51d26b6a0d1b77cb98531024ae3a86193583568eb6043d056",  # fe2af64e0 nanobot/templates/AGENTS.md
        "61b941bbfc6b64948fcaf367c261f0c3e000bf1f645d8626b9edaaf7830cf73c",  # 4a58b83ac nanobot/templates/AGENTS.md
        "b5d3a9f71da9ae2f28a431ed3edb32a622b56d9b7501aa8ae75dad87ea692dfd",  # 9ce9d2235 nanobot/templates/AGENTS.md
        "9d75d68ab015feff64a55c0ee61dd592084d7909527d210118358e500d9c0966",  # 794e634f2 nanobot/templates/AGENTS.md
        "bb4c73a88679380d74b4e60372141b9d9741333d06d988a5afb9713e2b8330b6",  # 052ad0998 nanobot/templates/AGENTS.md
        "5147a37e8326089d78e1639fa0ecd0c88e5a2b1e7dce4652d2457e98289b5dd5",  # f976ddcca nanobot/templates/AGENTS.md
        "0fc3ed4f125fb51540ada6189db8b0dbd653cfd36ea87395fc27e01a56762218",  # 652838b4c kohaku/templates/AGENTS.md
        "dcece2c1b8d0d51ae91c7abfd5b79ce732e1073eb006e35197af18041ca94567",  # 814291fc9 kohaku/templates/AGENTS.md
        "68b91afdd8958d20de7e913cba598d0bc2f4aaf0cdd70d73d306e1816a4ca906",  # bd40dbdd3 kohaku/templates/AGENTS.md
        "4eabbb803b95c48a85f9228ae2a976e6387a03d3c674d318093309ef874f461b",  # 79001e60d kohaku/templates/AGENTS.md
        "5f0b3341e4cb72f6896b13ce368c69a3e4f1d6e11441cf635ec6866801f3a2b7",  # f009253e3 kohaku/templates/AGENTS.md
    }),
    "SOUL.md": frozenset({
        "4c94411ddfd965484aa8ac9981561324b8035c026bb903d5d379adea41ec53e8",  # d4cc48afd workspace/SOUL.md
        "191deef7de8256bc73315acffb75718419cf34ad91820630e62e5866a19616df",  # e4376896e nanobot/cli/commands.py inline
        "42b20573f6738205dace3cfad0ea9d78dc710a275801527664a75d34fb2dc387",  # c7d10de25 nanobot/templates/SOUL.md
        "e746122ec022c5680d36e4de7fe2b27e6d9da3c4c5cc2726cf653f61ef2ae786",  # edb821e10 nanobot/templates/SOUL.md
        "86b53ca1a6961638e9c569181e6fd361edde839ed245ddf2dcd1480371b6df40",  # 1c5379035 nanobot/templates/SOUL.md
        "6c43514d333c982fd9273955d37029b92d1bf675c9cea7d8403554f3cda3ad52",  # 34e8f97b1 nanobot/templates/SOUL.md
        "34cb8ffca9dcb097be57e03b39a1570b9adecd3f4c2101720fe9827b62e1b1d9",  # b189a3764 nanobot/templates/SOUL.md
        "31cf6b55afbb00a8a72ae970e4d56b1e475d743c559bf801b16a239483e1feb2",  # 51f11a854 nanobot/templates/SOUL.md
        "0351091f89de5e7162f4883af295fe0af039c3f78f93cb1232e9aa7dcb49cf6f",  # e260d9b31 nanobot/templates/SOUL.md
        "5dbde105eae5eda9a0851f223e0212431809f8d6f6da0112a320159ea886bc82",  # 27d4a5549 nanobot/templates/SOUL.md
        "282443ca1f5e4a71d29c81c8598483120f930ba764573744c10c9b0b44d6439f",  # 814291fc9 kohaku/templates/SOUL.md
        "59cb9a0583a0ae7401160af13f95c5627be3dbaef2aec2ec210a361abdfc5623",  # bd40dbdd3 kohaku/templates/SOUL.md
    }),
    "USER.md": frozenset({
        "4a69b5be617ad5a182d7411d76e3c42ed6483e3c737308f481d64c6e3ccc89c1",  # d4cc48afd workspace/USER.md
        "5a123732924355249902cbb281201326821f23fe39429252d75dfae60eb87832",  # e4376896e nanobot/cli/commands.py inline
        "2cdf850d2f0b25bd27cb357f8b7a60034b56de4eeaf3de8fa1eda34eb1d3a094",  # 652838b4c kohaku/templates/USER.md
        "c3aa886eade69190db767b6257bed5d023c31b8a91a314978a349fc3ca461817",  # bd40dbdd3 kohaku/templates/USER.md
    }),
    "TOOLS.md": frozenset({
        "8881bd86aac73e3afede4c6cb7d9001270ff7f52068759b6cb3627e136fadb50",  # d4cc48afd workspace/TOOLS.md
        "b8193f5efe25254dbc5de3517db2d829fac8b02bd794af74041b0f4ea73bb7d8",  # bf1dc7c0d workspace/TOOLS.md
        "3cb8ae8ee1126b79d5020ad4715102cc155ba2afe55685f2f11ae4c5990afbbe",  # 30361c930 nanobot/templates/TOOLS.md
        "7b30433b7777834e08224c9616c34313e0218ce23f1a65a4f7e09460581e5d1e",  # 577b3d104 nanobot/templates/TOOLS.md
        "8e2d4348afa5558b1a9bfd21154a10caa4553937534e54713192c5faddfaa13f",  # 0fd4788b0 nanobot/templates/TOOLS.md
        "e6143d0a762ae0e332e88335b6893e1e37f68f89efda4d7b3d70f0170b15a10a",  # 15cc9b23b nanobot/templates/TOOLS.md
        "b4d680aa68783fff7d8da9e84457985e47b8707795f1092359d36bcd89960b38",  # 9a6aa1b75 nanobot/templates/TOOLS.md
        "3865645a82aa34a88e7c2f0073d6ac204cac72252df4f9936fcf1554a8818ef2",  # 3d92cd53e nanobot/templates/TOOLS.md
        "9383e225c6f8d19a3a6dfd5f2944c7e17b5d392b0de868f04418c9dfa1b009c4",  # 263c4004b nanobot/templates/TOOLS.md
        "f0609b29df53ea27ba3f4c14a2f24f2385fc66132fafe8f9bc90cda551c62cfe",  # f9cb0f22b nanobot/templates/TOOLS.md
        "54ee9786761894129dd52390df1d161a0ea376fd38d177a10b6e7acd452bf202",  # 7e3af8c38 nanobot/templates/TOOLS.md
        "4c56f2fc92ac5dbd43c011f62acb148b76872ce1a72717552bf9ea02a75deafd",  # 652838b4c kohaku/templates/TOOLS.md
        "b7a6c0face8d07d64f206b6532162d578750663b7b5469f2fbff822b8ae082a4",  # 814291fc9 kohaku/templates/TOOLS.md
    }),
    "IDENTITY.md": frozenset({
        "82592836db3ff5e58410c218ff5be6f232cdf59107d3a396b50645800d53ec31",  # 1c5379035 nanobot/templates/IDENTITY.md
        "8519eb8862f0bb9c3774d8f607e14370213039c38739fec45b021ac7a02ef694",  # 27d4a5549 nanobot/templates/IDENTITY.md
        "925a9977d1980768b7bc546d7863c8a3dc816ab5a0aefde1dc30ef2a03720743",  # bd40dbdd3 kohaku/templates/IDENTITY.md
    }),
    "memory/MEMORY.md": frozenset({
        "d22710640c228b702c0d8d36196040ed56a734c13ca69afd14cb5888c894bb76",  # d4cc48afd workspace/memory/MEMORY.md
        "7787f036dd0663a3c2f139cf30c4582b8efe033e431a1a78c7fa32dc5bbd7b29",  # e4376896e nanobot/cli/commands.py inline
        "6632103aee2f6cec744dee940e69a2e5080ea85dbbd026bc484f73272f8f23fc",  # 652838b4c kohaku/templates/memory/MEMORY.md
        "b8aac635cc55f0fedcc8396cc6248099758799d8855f6469f00faad5c1f37b49",  # bd40dbdd3 kohaku/templates/memory/MEMORY.md
    }),
}
