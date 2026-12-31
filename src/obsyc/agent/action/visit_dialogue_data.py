"""Exact, ordered button groups for Chinese neighbor visits, no dialogue transcripts.

Source: https://wiki.biligame.com/xbgd/友邻对话 (ten residents, 日常对话 / 事件对话).
To add a group, pass all button labels in screen order to visit_dialogue.group_key.
Only include non-interactive 随口聊聊/连续话题, 询问喜好/聊起喜好 and the
给你起昵称 and 换个称呼叫友邻 menus. Indexes are zero-based. Do not add inferred choices.
"""

# Normal small talk: reply to the first entry only after matching the whole set.
SMALL_TALK = {
    "云果": {
        "11914fea94d902295d7b", "1a6a7dd630d635874a09", "33d8000beab04d1db709", "3b7b04bbf959d005e0f1",
        "5f9403592f6e08496748", "6ea8a99473113a683a64", "95fe61d9c2df9e4052e6", "9ff8d9c3371919d89a57",
        "a94c030c8f1ac6987d8f", "d1af0095c59718f21543",
    },
    "伊佐奇": {
        "0336f86f8678ca40187f", "094da3204492efe89bca", "36acb8490b2a3dae7c4f", "4565bdc5943569bf2124",
        "a11cc4f10df43d3eff99", "be8ec65b8c8ca46fb8a2", "c1326eea92df73e94292", "e30791f1ba00c62c3c86",
        "efe0eaddbcc6c189163d", "fa40e890bb2a56ae209f",
    },
    "哈佩诺": {
        "052c70c3b464c23f9629", "0aad917d3878ae9bbf60", "0b7d87f9d41c7b61a193", "877daa6e2ba257804be5",
        "ca78f7e72f8a5fc1a608", "cca01d63795b7e80a12c", "d985f3564af613414a52",
    },
    "多杰朗": {
        "20d1a9a4d257e660b78a", "28485f9ff462f2b0237a", "5a6a12987d8c704a6d28", "6bafc21ca8c4a4bf6c6c",
        "73481eaed0dd68127685", "738c6453e25282c7a298", "8429664108e311634097", "a7fd6a1daf84b8147f06",
        "b995e808a4923ba9c9ab", "d6ee0bdca97f7463e299",
    },
    "缇卡": {
        "0517e825474cfb480297", "226b0f50fc14e53adfd7", "3231778a452f66b2ad2f", "5761920018f8fea00e9b",
        "65c0ffc2daeac753735a", "72925929d27ba9ae44fd", "a13c8c7e564dbdbb2ddb", "a77c36348bb41da6d60d",
        "bf3363567b2180943a4f", "f84c25a14a005458069c",
    },
    "萨飞里": {
        "020b785daea2e987c5d3", "0ce4e4dd201a0b8744aa", "20252bf1d4d187b499d3", "3ccca7f97a560441cf68",
        "569bc7e144bbc83ae9ae", "586f81f910ad1b060de2", "89c7bfbfd04a4af1c739", "968d489397b4582f8223",
        "d6436221c35b4a81dcf3", "e7d2fa7dd23a73c4d616",
    },
    "蛮蛮": {
        "11a068f7fd9414047b4f", "410356c84b5f555a0370", "4977f28803dda3e511d8", "55711f4c67a72732dda8",
        "9e884dd889b1834ef3ff", "9fe0bc2253f2822aae3c", "b3e0128151802c9477e7", "c3f8a9ff80d49d65499e",
        "fc13e793366cd5e7065f",
    },
    "热贝尔": {
        "0057647141941261ce28", "0e85b57c02771898e3ea", "6d969d1e43300f704d12", "6f35c8a88b9b58c3b344",
        "8b46a346eaf652271413", "8dc8af9c491de8dce2be", "e5ae60b2cca856003c7b",
    },
    "绵朵莉": {
        "160bf489149406da81fe", "1c0a8802ed42c4fc44c6", "3cdd8e7be15545fefe65", "44df7e46d66a6380de01",
        "473d7395dd010646b17c", "ae39a11bee1eecc4bb12", "bb52fc02ca2fbba9e1f9", "d51e1ea19dff72941bab",
        "ec65a68f8ef31cb22499",
    },
    "鹤玉": {
        "245953e34833876458ce", "39ecaa4d2e023ea58011", "5fa0573caa45900855af", "76252e3c6d4e46f6c689",
        "972153b7735204b25f0a", "c9f32e7cc17beed00520", "d64ba18450884d709069", "ed4f893b96201e05a244",
    },
}

# 0 = acknowledge existing memory, 1/3 = no free-text entry.
PREFERENCE_REPLIES = {
    0: {
        "0060c5120715cfa3da9d", "05b39831d93d9e4c69e7", "095f04869befeaca09c0", "0ba09f4d93c4982c12fb",
        "12936911b482a5f44860", "13b0bc6e9a79b01bd917", "13c96a4f595ee96bf3cb", "13e8573919a898234280",
        "14db4827eac7b3a2fed8", "17477720e73ae09daa04", "1763dc9a477a9d5e4bcc", "1c46b4fed54fc4f4504f",
        "1da2205afae250aef87a", "1f0445d1b678f83b1fc9", "1ff04f440954a73ac38f", "24fcd1c2815a839e0995",
        "2692a7e0b18767cf6ae0", "26d55158301ffec358a0", "281accd1d7862a0f110f", "28a8e188bb7aeb002cbb",
        "2a00d1c6d304a470f0e4", "2a28d7465d830b530c38", "2bae961c57f1ad99f35f", "2c4bfba9d14b9b445916",
        "2d2669a5168aa768c4fd", "2d29f8aed34b5ec106af", "2ed73676aa0c808d8370", "32d6feff3ecbc31a38f2",
        "36c5ad09780865d23adf", "3846daaa98cb0b6dcf00", "3a898197f8401a52f656", "3bfbf1bf72ca0b65964c",
        "3f2fcd9897f2fc68321a", "43814d886b2e572691f5", "470b43b549b0c1fdf748", "490bb66c390da4a51137",
        "4a7b02df10fa6f8655ce", "4c21c78fc07473615aaf", "4d3031660ee6624b9df1", "4e7fb970a1154341a2b0",
        "50aa819796bb06a00faf", "538d41bec6d4a4023e53", "5660d84f10a4d5080961", "5f3d58f9169908b59857",
        "5f85cf2dc99f7c6783e3", "6268e1b0632183829b40", "670a54e64faa2c95acab", "68fc6b208c8ac2eccf9b",
        "6a6ee67627ac5a0e988c", "77e521e4ddf3521f6b77", "78b1111715f1e23d240f", "809a7a298750f967f8b4",
        "80c82e86204c308c7fd2", "80cb34bd362d9b4ca9df", "80e36f549e7640411f93", "8268bc924d5e15d538e8",
        "87cb9302e0746f3c180a", "8ad1af677e3b52cf8652", "9201ff212c95674fa1f3", "9499c36113689979907c",
        "953b8a34d20cdd0edec2", "95ad1788e5094b688ded", "97eea2d50f81340d0c03", "980fece4763fae443453",
        "9b6c7aae49ae1461a5ba", "9d05c40ec1d096340e93", "9fc9421007ea98b26d9d", "a21c54f81044341a93d0",
        "a2ebf0f3c16d4614b510", "a93cf63201df990b0393", "a9911517040cfac36179", "ab1eb28bb1525f7320e0",
        "ae55fcdec35426f408e9", "ae76f4185704242c950d", "b20f0d91d5c814578a39", "b6343250fbd0ac9152fc",
        "b8f3ffe762a15ee028af", "c08d9d4e3088eca83df2", "c1a7010fec528a5e0994", "c603c077d2f5b090012d",
        "ca84fbfcf27fcc21a292", "cbce56c4b5b656f51e5d", "ce4798cd6764652b44c0", "d17a647441c4a5ae967b",
        "d28d5e853679300d05eb", "db86bcc881856b7133d7", "dca608dc5432640b744e", "dd83fe167d0c2fa27b50",
        "dde7ce2e99f3a28cd7be", "de94000cf29e7dfac8f2", "deb2d6c2826979526508", "deee6606be9533111862",
        "df49e3c80a3c5b0af87b", "e0a4292ecf9ba1aae434", "e0fa96ddc1ab1c7c4aa2", "e3a97e2c29d95bb57303",
        "e64a4b3025e5e0fd64cd", "e661c6117284504966e0", "e86a2046fa50f9cd662b", "ebf073441f3204be0252",
        "ed49a57ad1be3a01b435", "ed781d1ff9b2c79d8fc5", "edbb2fae4e2b45fffbed", "ee3b9c992cf8f9e5c921",
        "f0ec32093e26c5086a73", "f53d2c06ce9609f0dd42", "f7c5455de8ab0397ce9d", "f8b807b4ff918428bfa0",
        "fbc815b0c865adb84f5b", "fdc4791890c6827be221",
    },
    1: {
        "477de255d266701202ec", "4df8b4a211dbcae9bd80", "57d4b560a3b4f8daece8", "5c58b1411a28a056dfef",
        "7ab5e3108ecb94475e79",
    },
    3: {
        "1ae4f38da3a7736b8c23", "223d68dec6cfcfea318c", "3c17b314d888ad3eec02", "5302118b2363e59b2ac5",
        "9e03391ba41434702b15", "c7115b5c14d7a88d291e", "ce6fba23d48fcccc5886", "d4abb9d9d4c4db07448f",
        "de10b4529eeb154a2a28", "f32e450ee0e460255e7b",
    },
}

# The third entry keeps the existing nickname. The last reverts to the real name.
KEEP_NICKNAME = {
    "云果": "e664a4a8b097b8d67fef",
    "伊佐奇": "9d77a427500f5e195eea",
    "哈佩诺": "914c5f486d3c72df5f47",
    "多杰朗": "668d16ca4f4cfb91e70a",
    "缇卡": "07e0d514c1be2c990751",
    "萨飞里": "d29442df2de558dd58e9",
    "蛮蛮": "6d61350d14a27d8ed5e3",
    "热贝尔": "f323fc21586c1aa56e7c",
    "绵朵莉": "2b86071a1f4c67eb0591",
    "鹤玉": "e664a4a8b097b8d67fef",
}

# 换个称呼叫友邻. Each verified pair is indexed as (nickname reply, real-name
# reply), for both the first invitation and a later request to reconsider.
RESIDENT_ADDRESS = {
    "云果": ("闷果儿", {"d8663e06b5c237f0a8bb", "d2d901dc5c115a763498"}),
    "绵朵莉": ("卷卷儿", {"0e695f94b961b8024130", "f562b03cbae3ce446420"}),
    "伊佐奇": ("小虎郎", {"f8daab9eb55bcb30ebe5", "9b128386fbcbc9e66a4b"}),
    "多杰朗": ("阿朗", {"e7fc7badf5939431652c", "d5d381cc8f19d1ffe438"}),
    "蛮蛮": ("阿蛮", {"7680d013b5570dea5bc4", "6511cd68d6541ad992d8"}),
    "热贝尔": ("叛逆小石头", {"29ada7592be8f0f3e035", "e001ccd689bfcc9e65f6"}),
    "鹤玉": ("小鹤儿", {"1acbe11124272e7b8a4f", "0e1dbc1fd94ab16f252c"}),
    "萨飞里": ("飞耳多", {"0b1d5e314aa2c845fd5f", "edbca6f5f0d48e7d7f4a"}),
    "哈佩诺": ("哈尔", {"0c21d31f4e9452bbee10", "b71c84ae3137f6d50b4e"}),
    "缇卡": ("毛坨坨", {"c19ab84bf9d636f583fd", "c71c3ab13464cbb6905c"}),
}
